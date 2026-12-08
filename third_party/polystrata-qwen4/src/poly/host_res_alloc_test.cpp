// src/poly/host_res_alloc_test.cpp - unit tests for #517 host residual fallback, exception safety,
// lock_loop headroom guard, and host registration overlap detection.
#include "host_res_alloc.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

constexpr int kErrAlreadyMapped = 208;      // cudaErrorAlreadyMapped ("resource already mapped")
constexpr int kErrOutOfMemory = 2;          // cudaErrorMemoryAllocation
constexpr size_t kQwen4RowBytes = 4 * 2048 * sizeof(float);   // 32,768 bytes (hc=4, n_embd=2048)
constexpr int kQwen4MaxReadRows = 65536;                      // 2,147,483,648 bytes (kReadBytes = 2 GiB)

struct FakeAlloc {
    int pinned_allocs = 0;
    int pinned_frees = 0;
    int pageable_allocs = 0;
    int pageable_frees = 0;
    int fallback_calls = 0;
    size_t last_fallback_bytes = 0;
    int last_fallback_err = 0;
    size_t pinned_cap_bytes = std::numeric_limits<size_t>::max();
    int pinned_fail_err = kErrAlreadyMapped;
    bool fail_pageable = false;
    std::vector<size_t> pinned_requests;

    int alloc_pinned(void** p, size_t n) {
        pinned_requests.push_back(n);
        if (n >= pinned_cap_bytes) {
            *p = nullptr;
            return pinned_fail_err;
        }
        *p = std::malloc(n);
        if (!*p) return kErrOutOfMemory;
        ++pinned_allocs;
        return 0;
    }

    void free_pinned(void* p) {
        std::free(p);
        ++pinned_frees;
    }

    void* alloc_pageable(size_t n) {
        if (fail_pageable) return nullptr;
        void* p = std::malloc(n);
        if (p) ++pageable_allocs;
        return p;
    }

    void free_pageable(void* p) {
        std::free(p);
        ++pageable_frees;
    }

    void on_fallback(size_t bytes, int err) {
        ++fallback_calls;
        last_fallback_bytes = bytes;
        last_fallback_err = err;
    }
};

void test_pinned_happy_path_and_reuse() {
    strata::poly::HostResBuffer buf;
    FakeAlloc fa;
    auto call = [&](int need) {
        return buf.ensure(
            need, kQwen4MaxReadRows, kQwen4RowBytes,
            [&](void** p, size_t n) { return fa.alloc_pinned(p, n); },
            [&](void* p) { fa.free_pinned(p); },
            [&](size_t n) { return fa.alloc_pageable(n); },
            [&](void* p) { fa.free_pageable(p); },
            [&](size_t b, int e) { fa.on_fallback(b, e); });
    };

    float* p1 = call(1500);
    CHECK(p1 != nullptr);
    CHECK(buf.pinned);
    CHECK(buf.rows == 4096);
    CHECK(buf.bytes == 4096 * kQwen4RowBytes);
    CHECK(fa.pinned_allocs == 1);
    CHECK(fa.fallback_calls == 0);

    // Smaller or equal read reuses existing buffer without reallocating.
    float* p2 = call(4096);
    CHECK(p2 == p1);
    CHECK(fa.pinned_allocs == 1);
    CHECK(fa.pinned_frees == 0);

    // Larger read frees previous pinned buffer and grows.
    float* p3 = call(5000);
    CHECK(p3 != nullptr);
    CHECK(buf.pinned);
    CHECK(buf.rows == 8192);
    CHECK(fa.pinned_allocs == 2);
    CHECK(fa.pinned_frees == 1);

    buf.release([&](void* p) { fa.free_pinned(p); }, [&](void* p) { fa.free_pageable(p); });
    CHECK(buf.ptr == nullptr && buf.rows == 0 && !buf.pinned && buf.bytes == 0);
    CHECK(fa.pinned_frees == 2 && fa.pageable_frees == 0);
}

void test_2gib_already_mapped_falls_back_to_pageable() {
    // Reproduces #517 geometry: Qwen4-35B-A3B 65536 rows * 32768 B = 2,147,483,648 B refused with
    // cudaErrorAlreadyMapped (208: "resource already mapped") on Windows WDDM.
    strata::poly::HostResBuffer buf;
    FakeAlloc fa;
    constexpr size_t k2GiB = size_t(2048) << 20;
    fa.pinned_cap_bytes = k2GiB;   // refuse >= 2 GiB
    fa.pinned_fail_err = kErrAlreadyMapped;

    // Allocate using tiny mock allocations via row_bytes=16? No, check exact 2 GiB math without actually
    // malloc'ing 2 GiB on small CI boxes: mock pageable allocator with a small sentinel buffer.
    char sentinel[64]{};
    int sentinel_frees = 0;
    size_t pageable_req = 0;

    float* p = buf.ensure(
        kQwen4MaxReadRows, kQwen4MaxReadRows, kQwen4RowBytes,
        [&](void** out, size_t n) {
            fa.pinned_requests.push_back(n);
            *out = nullptr;
            return kErrAlreadyMapped;
        },
        [&](void* q) { fa.free_pinned(q); },
        [&](size_t n) -> void* {
            pageable_req = n;
            ++fa.pageable_allocs;
            return sentinel;
        },
        [&](void* q) {
            CHECK(q == sentinel);
            ++sentinel_frees;
        },
        [&](size_t b, int e) { fa.on_fallback(b, e); });

    CHECK(p == reinterpret_cast<float*>(sentinel));
    CHECK(!buf.pinned);
    CHECK(buf.rows == kQwen4MaxReadRows);
    CHECK(buf.bytes == k2GiB);
    CHECK(fa.pinned_requests.size() == 1);
    CHECK(fa.pinned_requests[0] == k2GiB);
    CHECK(fa.fallback_calls == 1);
    CHECK(fa.last_fallback_bytes == k2GiB);
    CHECK(fa.last_fallback_err == kErrAlreadyMapped);
    CHECK(pageable_req == k2GiB);

    buf.release([&](void* q) { fa.free_pinned(q); }, [&](void* q) {
        CHECK(q == sentinel);
        ++sentinel_frees;
    });
    CHECK(fa.pinned_frees == 0);
    CHECK(sentinel_frees == 1);
    CHECK(buf.ptr == nullptr && buf.rows == 0 && !buf.pinned && buf.bytes == 0);
}

void test_rounded_2gib_retries_exact_pinned_before_pageable() {
    // 62000 rows rounds up to 65536 (2 GiB). If 2 GiB pinned is rejected by WDDM cap, retrying exact
    // 62000 rows (< 2 GiB) succeeds pinned without falling back to pageable.
    strata::poly::HostResBuffer buf;
    FakeAlloc fa;
    constexpr size_t k2GiB = size_t(2048) << 20;
    char pinned_sentinel[64]{};
    int pinned_sentinel_frees = 0;

    float* p = buf.ensure(
        62000, kQwen4MaxReadRows, kQwen4RowBytes,
        [&](void** out, size_t n) {
            fa.pinned_requests.push_back(n);
            if (n >= k2GiB) {
                *out = nullptr;
                return kErrAlreadyMapped;
            }
            *out = pinned_sentinel;
            ++fa.pinned_allocs;
            return 0;
        },
        [&](void* q) {
            CHECK(q == pinned_sentinel);
            ++pinned_sentinel_frees;
        },
        [&](size_t) -> void* {
            ++fa.pageable_allocs;
            return nullptr;
        },
        [&](void*) { ++fa.pageable_frees; },
        [&](size_t b, int e) { fa.on_fallback(b, e); });

    CHECK(p == reinterpret_cast<float*>(pinned_sentinel));
    CHECK(buf.pinned);
    CHECK(buf.rows == 62000);
    CHECK(buf.bytes == 62000 * kQwen4RowBytes);
    CHECK(fa.pinned_requests.size() == 2);
    CHECK(fa.pinned_requests[0] == k2GiB);
    CHECK(fa.pinned_requests[1] == 62000 * kQwen4RowBytes);
    CHECK(fa.fallback_calls == 0);
    CHECK(fa.pageable_allocs == 0);

    buf.release(
        [&](void* q) {
            CHECK(q == pinned_sentinel);
            ++pinned_sentinel_frees;
        },
        [&](void*) { ++fa.pageable_frees; });
    CHECK(pinned_sentinel_frees == 1);
    CHECK(fa.pageable_frees == 0);
}

void test_pinned_to_pageable_transition_and_recovery() {
    // Small pinned buffer -> grow into failing pinned size (switches cleanly to pageable) -> release
    // (simulating trim()) -> next small read recovers pinned again.
    strata::poly::HostResBuffer buf;
    FakeAlloc fa;
    fa.pinned_cap_bytes = 256 * 1024;   // refuse >= 256 KiB pinned (small sizes for fast real malloc)
    constexpr size_t kSmallRowBytes = 32;

    auto call = [&](int need) {
        return buf.ensure(
            need, 16384, kSmallRowBytes,
            [&](void** p, size_t n) { return fa.alloc_pinned(p, n); },
            [&](void* p) { fa.free_pinned(p); },
            [&](size_t n) { return fa.alloc_pageable(n); },
            [&](void* p) { fa.free_pageable(p); },
            [&](size_t b, int e) { fa.on_fallback(b, e); });
    };

    CHECK(call(1000) != nullptr);   // rounds to 4096 * 32 = 128 KiB -> pinned
    CHECK(buf.pinned && buf.rows == 4096);
    CHECK(fa.pinned_allocs == 1 && fa.pinned_frees == 0);

    CHECK(call(9000) != nullptr);   // rounds to 12288 * 32 = 384 KiB, exact 9000 * 32 = 288 KiB -> both >= 256 KiB -> pageable
    CHECK(!buf.pinned && buf.rows == 9000);
    CHECK(fa.pinned_frees == 1);    // previous pinned buffer freed via free_pinned
    CHECK(fa.pageable_allocs == 1 && fa.fallback_calls == 1);

    buf.release([&](void* p) { fa.free_pinned(p); }, [&](void* p) { fa.free_pageable(p); });
    CHECK(fa.pageable_frees == 1);

    CHECK(call(1000) != nullptr);   // pinned works again after trim
    CHECK(buf.pinned && buf.rows == 4096);
    CHECK(fa.pinned_allocs == 2);

    buf.release([&](void* p) { fa.free_pinned(p); }, [&](void* p) { fa.free_pageable(p); });
    CHECK(fa.pinned_frees == 2 && fa.pageable_frees == 1);
}

void test_total_oom_exception_safety_leaves_clean_empty_state() {
    // Regression test: previously Engine::read() assigned h_res_rows_ before hmalloc() threw,
    // leaving h_res_ == nullptr with h_res_rows_ > 0 (causing a null deref on the next read).
    strata::poly::HostResBuffer buf;
    FakeAlloc fa;
    constexpr size_t kSmallRowBytes = 32;

    float* p1 = buf.ensure(
        1000, 16384, kSmallRowBytes,
        [&](void** p, size_t n) { return fa.alloc_pinned(p, n); },
        [&](void* p) { fa.free_pinned(p); },
        [&](size_t n) { return fa.alloc_pageable(n); },
        [&](void* p) { fa.free_pageable(p); },
        [&](size_t b, int e) { fa.on_fallback(b, e); });
    CHECK(p1 != nullptr && buf.rows == 4096 && buf.pinned);

    fa.pinned_cap_bytes = 1;
    fa.fail_pageable = true;
    bool threw = false;
    try {
        (void) buf.ensure(
            8000, 16384, kSmallRowBytes,
            [&](void** p, size_t n) { return fa.alloc_pinned(p, n); },
            [&](void* p) { fa.free_pinned(p); },
            [&](size_t n) { return fa.alloc_pageable(n); },
            [&](void* p) { fa.free_pageable(p); },
            [&](size_t b, int e) { fa.on_fallback(b, e); });
    } catch (const std::runtime_error&) {
        threw = true;
    }

    CHECK(threw);
    CHECK(buf.ptr == nullptr);
    CHECK(buf.rows == 0);
    CHECK(!buf.pinned);
    CHECK(buf.bytes == 0);
    CHECK(fa.pinned_frees == 1);
}

void test_lock_loop_headroom_policy() {
    constexpr size_t k4GiB = size_t(4) << 30;
    constexpr size_t k32MiB = size_t(32) << 20;

    CHECK(!strata::poly::lock_loop_has_headroom(0, k4GiB, k32MiB));
    CHECK(!strata::poly::lock_loop_has_headroom(k4GiB, k4GiB, k32MiB));
    CHECK(!strata::poly::lock_loop_has_headroom(k4GiB - 1, k4GiB, k32MiB));
    CHECK(!strata::poly::lock_loop_has_headroom(k4GiB + k32MiB - 1, k4GiB, k32MiB));
    CHECK(strata::poly::lock_loop_has_headroom(k4GiB + k32MiB, k4GiB, k32MiB));
    CHECK(strata::poly::lock_loop_has_headroom(k4GiB * 2, k4GiB, k32MiB));
}

void test_host_registration_overlap_detection() {
    // Disjoint and adjacent ranges do not overlap.
    CHECK(!strata::poly::host_ranges_overlap(0x1000, 0x1000, 0x2000, 0x1000));
    CHECK(!strata::poly::host_ranges_overlap(0x2000, 0x1000, 0x1000, 0x1000));
    // Zero-length never overlaps.
    CHECK(!strata::poly::host_ranges_overlap(0x1000, 0, 0x1000, 0x1000));
    CHECK(!strata::poly::host_ranges_overlap(0x1000, 0x1000, 0x1000, 0));
    // Identical, partial, single-byte, and containment overlaps.
    CHECK(strata::poly::host_ranges_overlap(0x1000, 0x1000, 0x1000, 0x1000));
    CHECK(strata::poly::host_ranges_overlap(0x1000, 0x1001, 0x2000, 0x1000));
    CHECK(strata::poly::host_ranges_overlap(0x1800, 0x1000, 0x1000, 0x1000));
    CHECK(strata::poly::host_ranges_overlap(0x1000, 0x4000, 0x2000, 0x1000));
    CHECK(strata::poly::host_ranges_overlap(0x2000, 0x1000, 0x1000, 0x4000));
    // Near UINTPTR_MAX without wrap-around UB.
    const uintptr_t max_u = std::numeric_limits<uintptr_t>::max();
    CHECK(strata::poly::host_ranges_overlap(max_u - 16, 32, max_u - 8, 8));
    CHECK(!strata::poly::host_ranges_overlap(max_u - 32, 16, max_u - 16, 16));

    // Piece list helper skips unregistered or null entries and detects registered overlap.
    struct Piece {
        uint8_t* base;
        size_t bytes;
        bool registered;
    };
    uint8_t buf_a[4096]{};
    uint8_t buf_b[4096]{};
    std::vector<Piece> pieces = {
        {nullptr, 4096, true},
        {buf_a, 4096, false},   // cudaMallocHost piece (not cudaHostRegister'd)
        {buf_b, 2048, true},
    };
    CHECK(!strata::poly::host_range_overlaps_registered(pieces, buf_a, 4096));
    CHECK(strata::poly::host_range_overlaps_registered(pieces, buf_b, 2048));
    CHECK(strata::poly::host_range_overlaps_registered(pieces, buf_b + 1024, 2048));
    CHECK(!strata::poly::host_range_overlaps_registered(pieces, buf_b + 2048, 2048));
}

}  // namespace

int main() {
    test_pinned_happy_path_and_reuse();
    test_2gib_already_mapped_falls_back_to_pageable();
    test_rounded_2gib_retries_exact_pinned_before_pageable();
    test_pinned_to_pageable_transition_and_recovery();
    test_total_oom_exception_safety_leaves_clean_empty_state();
    test_lock_loop_headroom_policy();
    test_host_registration_overlap_detection();

    if (failed) {
        std::fprintf(stderr, "poly_host_res_alloc_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("poly_host_res_alloc_test: OK\n");
    return 0;
}

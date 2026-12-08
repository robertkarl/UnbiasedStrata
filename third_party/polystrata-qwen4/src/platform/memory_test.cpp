// src/platform/memory_test.cpp - plan v0.3 P0.1: lock_resident on a 256 MiB region (CPU only, no GPU, no model).
#include "strata/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace {
uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }

// #577: the file tier's unbuffered choice (true = the file cache keeps its reads, so they stay buffered)
int file_cache_keeps_cases() {
    using strata::platform::file_cache_keeps;
    struct Case { const char* what; double avail, arena, read; bool keeps; };
    const double experts = 71.7;   // UD-Q4_K_XL's routed experts
    const Case cases[] = {
        // the reporter's 96 GB PC (83.0 GiB available at start): 0.1.38 passed the budget asked for and every
        // shard's bytes (103.7 GiB) and went unbuffered
        {"96 GB, 0.1.38's inputs (budget 72, all shards)", 83.0, 72.0, 103.7, false},
        {"96 GB, budget 72, before the copy (arena = all experts)", 83.0, experts, 0.0, true},
        {"96 GB, budget 72, copy built (48.94 resident)", 83.0 - 48.94, 0.0, experts - 48.94, true},
        {"96 GB, budget 40, before the copy", 83.0, 40.0, experts - 40.0, true},
        {"96 GB, budget 40, copy built", 83.0 - 40.0, 0.0, experts - 40.0, true},
        // #357/#362's low-RAM PCs stay unbuffered
        {"64 GB, budget 40, before the copy", 55.0, 40.0, experts - 40.0, false},
        {"64 GB, budget 40, copy built", 15.0, 0.0, experts - 40.0, false},
        {"32 GB, budget 16, before the copy", 26.0, 16.0, experts - 16.0, false},
        {"32 GB, budget 16, copy built", 10.0, 0.0, experts - 16.0, false},
        {"32 GB, Q2_0 pack (34 GiB experts), budget 8", 26.0, 8.0, 34.0 - 8.0, false},
        {"nothing available", 0.0, 0.0, 1.0, false},
        {"arena larger than the RAM", 10.0, 20.0, 0.0, true},
    };
    int fail = 0;
    for (const Case& c : cases) {
        const bool got = file_cache_keeps(gib(c.avail), gib(c.arena), gib(c.read));
        std::printf("file_cache_keeps %-58s -> %s%s\n", c.what, got ? "buffered" : "unbuffered",
                    got == c.keeps ? "" : "   <-- WRONG");
        fail |= got != c.keeps;
    }
    // #1194, the Linux file tier: a skewed read set, so a twentieth of it (at least 1.5 GiB) is room enough
    const Case linux_cases[] = {
        {"#1194: 31 GB + 12 GB GPU, budget 18 built (6.4 avail, 13.6 read)", 6.4, 0.0, 13.6, true},
        {"#1194: before the copy (avail 25, arena 18, read 13.6)", 25.0, 18.0, 13.6, true},
        {"32 GB cgroup, budget 18, copy built (12.1 avail, 22 read)", 12.1, 0.0, 22.0, true},
        {"32 GB cgroup, budget 24, copy built (3.8 avail, 16 read)", 3.8, 0.0, 16.0, true},
        {"20 GB cgroup, budget 12, copy built (4.7 avail, 28 read)", 4.7, 0.0, 28.0, true},
        {"12 GB cgroup, budget 6, copy built (3.5 avail, 34 read)", 3.5, 0.0, 34.0, true},
        {"no room beside the margin (1 avail, 47 read)", 1.0, 0.0, 47.0, false},
        {"room under the 1.5 GiB floor (2.4 avail, 47 read)", 2.4, 0.0, 47.0, false},
        {"room a twentieth of the reads (3.4 avail, 47 read)", 3.4, 0.0, 47.0, true},
        {"room just under that (3.3 avail, 47 read)", 3.3, 0.0, 47.0, false},
        {"a big read set needs its twentieth (4 avail, 200 read)", 4.0, 0.0, 200.0, false},
        {"a big read set with that room (12 avail, 200 read)", 12.0, 0.0, 200.0, true},
        {"read less than the floor (2.5 avail, 1 read)", 2.5, 0.0, 1.0, true},
        {"nothing available", 0.0, 0.0, 1.0, false},
        {"arena larger than the RAM", 10.0, 20.0, 5.0, false},
    };
    for (const Case& c : linux_cases) {
        const bool got = file_cache_keeps(gib(c.avail), gib(c.arena), gib(c.read), 1ull << 30, 0.05, 3ull << 29);
        std::printf("file_cache_keeps (Linux file tier) %-52s -> %s%s\n", c.what, got ? "buffered" : "unbuffered",
                    got == c.keeps ? "" : "   <-- WRONG");
        fail |= got != c.keeps;
    }
    return fail;
}
}  // namespace

// #3237: the drive probe's decision
int file_tier_prefers_direct_cases() {
    using strata::platform::file_tier_prefers_direct;
    struct Case { const char* what; double held, direct, cached; bool direct_wins; };
    const Case cases[] = {
        {"#3237: 13% held, 8.18 vs 4.93 GB/s", 0.13, 8.18e9, 4.93e9, true},
        {"P1004 (measured): 1.65 vs 0.81 GB/s, 19% held: a slow drive keeps the cache", 0.19, 1.65e9, 0.81e9, false},
        {"a fast drive, the same ratio as P1004 (8 vs 4 GB/s)", 0.19, 8.0e9, 4.0e9, true},
        {"just under the 4 GB/s floor", 0.10, 3.9e9, 1.0e9, false},
        {"a third held, direct 1.4x: not enough", 0.35, 5.6e9, 4.0e9, false},
        {"a third held, direct 1.6x", 0.35, 6.4e9, 4.0e9, true},
        {"under 30% held, direct 1.3x", 0.20, 5.2e9, 4.0e9, true},
        {"under 30% held, direct 1.2x", 0.20, 4.8e9, 4.0e9, false},
        {"half held or more: the cache, however fast the drive", 0.5, 9e9, 1e9, false},
        {"no cached-path figure", 0.1, 5e9, 0.0, false},
        {"no direct figure", 0.1, 0.0, 5e9, false},
        {"a hard disk (direct 2x, under the floor): the cache", 0.1, 0.2e9, 0.1e9, false},
    };
    int fail = 0;
    for (const Case& c : cases) {
        const bool got = file_tier_prefers_direct(c.held, c.direct, c.cached);
        std::printf("file_tier_prefers_direct %-62s -> %s%s\n", c.what, got ? "unbuffered" : "cache",
                    got == c.direct_wins ? "" : "   <-- WRONG");
        fail |= got != c.direct_wins;
    }
    return fail;
}

int page_align_range_cases() {
    using strata::platform::page_align_range;
    int fail = 0;
    const auto z = page_align_range(nullptr, 4096, 4096);
    fail |= z.first != 0 || z.second != 0;
    const auto z2 = page_align_range((const void*) 0x1000, 0, 4096);
    fail |= z2.first != 0 || z2.second != 0;

    // Non-page-aligned start & length spans outward to page boundaries on both 4 KiB and 16 KiB pages.
    const auto r4 = page_align_range((const void*) uintptr_t(0x1000 + 13), 4096, 4096);
    fail |= r4.first != uintptr_t(0x1000) || r4.second != 8192;
    const auto r16 = page_align_range((const void*) uintptr_t(0x4000 + 1), 16384 - 1, 16384);
    fail |= r16.first != uintptr_t(0x4000) || r16.second != 16384;
    std::printf("page_align_range_cases: %s\n", fail ? "FAILED" : "OK");
    return fail;
}

int lock_resident_ranges_cases() {
    const uint64_t b1 = 128ull << 10;
    const uint64_t b2 = 1ull << 20;
    void* p1 = std::malloc(b1);
    void* p2 = std::malloc(b2);
    if (!p1 || !p2) {
        std::free(p1);
        std::free(p2);
        return 1;
    }
    std::memset(p1, 2, b1);
    std::memset(p2, 3, b2);
    const std::vector<std::pair<void*, uint64_t>> ranges = {
        {(uint8_t*) p1 + 17, b1 - 17},
        {p2, b2},
    };
    const uint64_t expected = (b1 - 17) + b2;
    const strata::platform::LockResult r = strata::platform::lock_resident_ranges(ranges);
    std::printf("lock_resident_ranges: ok=%d locked=%llu (%s)\n", (int) r.ok,
                (unsigned long long) r.locked_bytes, r.note.c_str());
    int fail = 0;
    // Empty / nullptr ranges must fail closed (ok == false, locked_bytes == 0).
    const strata::platform::LockResult empty_res = strata::platform::lock_resident_ranges({
        {nullptr, 4096},
        {p1, 0},
    });
    fail |= empty_res.ok || empty_res.locked_bytes != 0;

    // Mixed nullptr + valid range locks only valid range and succeeds.
    const strata::platform::LockResult mixed_res = strata::platform::lock_resident_ranges({
        {nullptr, 4096},
        {p2, b2},
    });
    if (mixed_res.ok || mixed_res.locked_bytes > 0) {
        fail |= !(mixed_res.ok && mixed_res.locked_bytes == b2);
        strata::platform::unlock_resident(p2, b2);
    }

    if (r.ok || r.locked_bytes > 0) {
        fail |= !(r.ok && r.locked_bytes == expected);
        strata::platform::unlock_resident(ranges[0].first, ranges[0].second);
        strata::platform::unlock_resident(ranges[1].first, ranges[1].second);
    }
#if defined(_WIN32)
    // Partial failure test: valid 64 KiB region followed by uncommitted MEM_RESERVE region.
    void* valid = VirtualAlloc(nullptr, 64ull << 10, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    void* reserved_only = VirtualAlloc(nullptr, 64ull << 10, MEM_RESERVE, PAGE_NOACCESS);
    if (valid && reserved_only) {
        std::memset(valid, 5, 64ull << 10);
        const std::vector<std::pair<void*, uint64_t>> partial = {
            {valid, 64ull << 10},
            {reserved_only, 64ull << 10},
        };
        const strata::platform::LockResult pr = strata::platform::lock_resident_ranges(partial);
        std::printf("lock_resident_ranges (partial): ok=%d locked=%llu (%s)\n", (int) pr.ok,
                    (unsigned long long) pr.locked_bytes, pr.note.c_str());
        fail |= !(pr.ok && pr.locked_bytes == (64ull << 10));
        strata::platform::unlock_resident(valid, 64ull << 10);
    }
    if (valid) VirtualFree(valid, 0, MEM_RELEASE);
    if (reserved_only) VirtualFree(reserved_only, 0, MEM_RELEASE);
#endif
    std::free(p1);
    std::free(p2);
    return fail;
}

#if defined(_WIN32)
bool is_page_locked_win32(void* page_ptr) {
    PSAPI_WORKING_SET_EX_INFORMATION info{};
    info.VirtualAddress = page_ptr;
    if (!QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info))) return false;
    return info.VirtualAttributes.Valid && info.VirtualAttributes.Locked;
}

bool get_ws_win32(SIZE_T& min_ws, SIZE_T& max_ws, DWORD& flags) {
    return GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min_ws, &max_ws, &flags) != FALSE;
}

int partial_4mib_chunk_tracking_and_unlock() {
    SIZE_T base_min = 0, base_max = 0;
    DWORD base_flags = 0;
    if (!get_ws_win32(base_min, base_max, base_flags)) return 1;

    constexpr uint64_t kReserve = 128ull << 20;
    constexpr uint64_t kCommit = 72ull << 20;   // 64 MiB + 2 * 4 MiB
    void* span = VirtualAlloc(nullptr, (SIZE_T) kReserve, MEM_RESERVE, PAGE_READWRITE);
    if (!span) return 1;
    if (!VirtualAlloc(span, (SIZE_T) kCommit, MEM_COMMIT, PAGE_READWRITE)) {
        VirtualFree(span, 0, MEM_RELEASE);
        return 1;
    }
    std::memset(span, 0x5A, (SIZE_T) kCommit);

    int fail = 0;
    // 1. Exact-range unlock via lr.locked_ranges
    {
        const strata::platform::LockResult lr = strata::platform::lock_resident_ranges({{span, kReserve}});
        std::printf("partial_4mib_chunk_tracking: ok=%d locked=%llu MiB ranges=%zu (%s)\n", (int) lr.ok,
                    (unsigned long long) (lr.locked_bytes >> 20), lr.locked_ranges.size(), lr.note.c_str());
        fail |= !lr.ok || lr.locked_bytes != kCommit;
        fail |= lr.locked_ranges.size() != 1;
        if (lr.locked_ranges.size() == 1) {
            fail |= lr.locked_ranges[0].first != span || lr.locked_ranges[0].second != kCommit;
        }
        fail |= !is_page_locked_win32(span);
        fail |= !is_page_locked_win32((uint8_t*) span + (64ull << 20));
        fail |= !is_page_locked_win32((uint8_t*) span + (68ull << 20));

        SIZE_T cur_min = 0, cur_max = 0;
        DWORD cur_flags = 0;
        fail |= !get_ws_win32(cur_min, cur_max, cur_flags);
        fail |= cur_min < base_min + (SIZE_T) kCommit;

        for (const auto& rg : lr.locked_ranges) {
            strata::platform::unlock_resident(rg.first, rg.second);
        }
        fail |= is_page_locked_win32(span);
        fail |= is_page_locked_win32((uint8_t*) span + (64ull << 20));
        fail |= is_page_locked_win32((uint8_t*) span + (68ull << 20));
        SetLastError(0);
        const BOOL extra_unlock = VirtualUnlock(span, 4096);
        fail |= (extra_unlock != FALSE) || (GetLastError() != ERROR_NOT_LOCKED);

        fail |= !get_ws_win32(cur_min, cur_max, cur_flags);
        fail |= cur_min != base_min;
    }

    // 2. Legacy oversized-span unlock (e.g. pinned.cu calling unlock_resident(span, 128 MiB))
    {
        const strata::platform::LockResult lr = strata::platform::lock_resident_ranges({{span, kReserve}});
        fail |= !lr.ok || lr.locked_bytes != kCommit;
        fail |= !is_page_locked_win32(span);
        fail |= !is_page_locked_win32((uint8_t*) span + (64ull << 20));
        fail |= !is_page_locked_win32((uint8_t*) span + (68ull << 20));

        strata::platform::unlock_resident(span, kReserve);
        fail |= is_page_locked_win32(span);
        fail |= is_page_locked_win32((uint8_t*) span + (64ull << 20));
        fail |= is_page_locked_win32((uint8_t*) span + (68ull << 20));
        SetLastError(0);
        const BOOL extra_unlock = VirtualUnlock((uint8_t*) span + (68ull << 20), 4096);
        fail |= (extra_unlock != FALSE) || (GetLastError() != ERROR_NOT_LOCKED);

        SIZE_T cur_min = 0, cur_max = 0;
        DWORD cur_flags = 0;
        fail |= !get_ws_win32(cur_min, cur_max, cur_flags);
        fail |= cur_min != base_min;
    }

    VirtualFree(span, 0, MEM_RELEASE);
    std::printf("partial_4mib_chunk_tracking_and_unlock: %s\n", fail ? "FAILED" : "OK");
    return fail;
}

int unaligned_boundary_page_multi_chunk_test() {
    SIZE_T base_min = 0, base_max = 0;
    DWORD base_flags = 0;
    if (!get_ws_win32(base_min, base_max, base_flags)) return 1;

    constexpr uint64_t kBytes = 80ull << 20;
    void* p = VirtualAlloc(nullptr, (SIZE_T) kBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) return 1;
    std::memset(p, 0x3C, (SIZE_T) kBytes);

    int fail = 0;
    void* unaligned = (uint8_t*) p + 17;
    const uint64_t req_bytes = kBytes - 17;

    // 1. Lock and unlock via lr.locked_ranges
    {
        const strata::platform::LockResult lr = strata::platform::lock_resident_ranges({{unaligned, req_bytes}});
        fail |= !lr.ok || lr.locked_bytes != req_bytes;
        fail |= lr.locked_ranges.size() != 1;
        fail |= !is_page_locked_win32((uint8_t*) p + (64ull << 20));
        fail |= !is_page_locked_win32((uint8_t*) p + (76ull << 20));
        for (const auto& rg : lr.locked_ranges) strata::platform::unlock_resident(rg.first, rg.second);
        fail |= is_page_locked_win32(p);
        fail |= is_page_locked_win32((uint8_t*) p + (64ull << 20));
        fail |= is_page_locked_win32((uint8_t*) p + (76ull << 20));
    }

    // 2. Lock and unlock via legacy unaligned (unaligned, req_bytes) across 64 MiB boundary
    {
        const strata::platform::LockResult lr = strata::platform::lock_resident(unaligned, req_bytes);
        fail |= !lr.ok || lr.locked_bytes != req_bytes;
        strata::platform::unlock_resident(unaligned, req_bytes);
        fail |= is_page_locked_win32(p);
        fail |= is_page_locked_win32((uint8_t*) p + (64ull << 20));
        fail |= is_page_locked_win32((uint8_t*) p + (76ull << 20));
    }

    SIZE_T cur_min = 0, cur_max = 0;
    DWORD cur_flags = 0;
    fail |= !get_ws_win32(cur_min, cur_max, cur_flags);
    fail |= cur_min != base_min;

    VirtualFree(p, 0, MEM_RELEASE);
    std::printf("unaligned_boundary_page_multi_chunk_test: %s\n", fail ? "FAILED" : "OK");
    return fail;
}

int working_set_multi_region_partial_and_failed_restore() {
    SIZE_T base_min = 0, base_max = 0;
    DWORD base_flags = 0;
    if (!get_ws_win32(base_min, base_max, base_flags)) return 1;

    constexpr uint64_t kReg = 16ull << 20;
    constexpr uint64_t kFailReg = 64ull << 20;
    void* reg_a = VirtualAlloc(nullptr, (SIZE_T) kReg, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    void* reg_b = VirtualAlloc(nullptr, (SIZE_T) kReg, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    void* reg_res = VirtualAlloc(nullptr, (SIZE_T) kFailReg, MEM_RESERVE, PAGE_NOACCESS);
    if (!reg_a || !reg_b || !reg_res) {
        if (reg_a) VirtualFree(reg_a, 0, MEM_RELEASE);
        if (reg_b) VirtualFree(reg_b, 0, MEM_RELEASE);
        if (reg_res) VirtualFree(reg_res, 0, MEM_RELEASE);
        return 1;
    }
    std::memset(reg_a, 0x11, (SIZE_T) kReg);
    std::memset(reg_b, 0x22, (SIZE_T) kReg);

    int fail = 0;
    SIZE_T min_a = 0, min_b = 0, min_after_a = 0, min_after_b = 0, dummy_max = 0;
    DWORD dummy_flags = 0;

    const auto lr_a = strata::platform::lock_resident(reg_a, kReg);
    fail |= !lr_a.ok || lr_a.locked_bytes != kReg;
    fail |= !get_ws_win32(min_a, dummy_max, dummy_flags);
    fail |= min_a < base_min + (SIZE_T) kReg;

    const auto lr_b = strata::platform::lock_resident(reg_b, kReg);
    fail |= !lr_b.ok || lr_b.locked_bytes != kReg;
    fail |= !get_ws_win32(min_b, dummy_max, dummy_flags);
    fail |= min_b < base_min + (SIZE_T) (2 * kReg);
    // Must not stack another 512 MiB margin on top of the first margin.
    fail |= min_b >= base_min + (SIZE_T) (2 * kReg) + ((SIZE_T) 1024 << 20);

    strata::platform::unlock_resident(reg_a, kReg);
    fail |= !get_ws_win32(min_after_a, dummy_max, dummy_flags);
    fail |= !(min_after_a < min_b && min_after_a >= base_min + (SIZE_T) kReg);
    fail |= !is_page_locked_win32(reg_b);

    strata::platform::unlock_resident(reg_b, kReg);
    fail |= !get_ws_win32(min_after_b, dummy_max, dummy_flags);
    fail |= min_after_b != base_min;

    // Total failure must restore baseline without leaving min_ws inflated.
    const auto lr_fail = strata::platform::lock_resident(reg_res, kFailReg);
    fail |= lr_fail.ok || lr_fail.locked_bytes != 0 || !lr_fail.locked_ranges.empty();
    SIZE_T min_after_fail = 0;
    fail |= !get_ws_win32(min_after_fail, dummy_max, dummy_flags);
    fail |= min_after_fail != base_min;

    VirtualFree(reg_a, 0, MEM_RELEASE);
    VirtualFree(reg_b, 0, MEM_RELEASE);
    VirtualFree(reg_res, 0, MEM_RELEASE);
    std::printf("working_set_multi_region_partial_and_failed_restore: %s\n", fail ? "FAILED" : "OK");
    return fail;
}
#endif

int main() {
    int fail_keeps = file_cache_keeps_cases() | file_tier_prefers_direct_cases() | page_align_range_cases() |
                     lock_resident_ranges_cases();
#if defined(_WIN32)
    fail_keeps |= partial_4mib_chunk_tracking_and_unlock() | unaligned_boundary_page_multi_chunk_test() |
                  working_set_multi_region_partial_and_failed_restore();
#endif
    const uint64_t bytes = 256ull << 20;
    void* p = std::malloc(bytes);
    if (p == nullptr) return 2;
    std::memset(p, 1, bytes);
    const strata::platform::LockResult r = strata::platform::lock_resident(p, bytes);
    std::printf("lock_resident: ok=%d locked=%llu MiB (%s)\n", (int) r.ok, (unsigned long long) (r.locked_bytes >> 20),
                r.note.c_str());
    // The system refused the lock (a container or a shell with a small `ulimit -l`: RLIMIT_MEMLOCK of 8 MiB, no CAP_IPC_LOCK): nothing was locked, so the
    // lock itself cannot be tested here.  The cases above still count; the test then reports "skipped" (exit 77) with the reason, not a failure.
    const bool lock_refused = !r.ok && r.locked_bytes == 0;
    int fail = (lock_refused ? 0 : !(r.ok && r.locked_bytes == bytes)) | fail_keeps;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
    std::printf("working set %llu MiB\n", (unsigned long long) (pmc.WorkingSetSize >> 20));
    fail |= pmc.WorkingSetSize < bytes;
#endif
    strata::platform::unlock_resident(p, bytes);
    std::free(p);
    if (!fail && lock_refused) {
        std::printf("platform_memory_test: SKIPPED, the system refused to lock %llu MiB (%s); raise the memory-lock limit to run it\n",
                    (unsigned long long) (bytes >> 20), r.note.c_str());
        return 77;
    }
    std::printf("platform_memory_test: %s\n", fail ? "FAILED" : "OK");
    return fail;
}

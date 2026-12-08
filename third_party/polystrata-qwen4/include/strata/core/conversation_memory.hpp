#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <string>

namespace strata::core {

// The RAM a runtime allocation (parking a conversation, saving or restoring a session file) may still take.
//
// available_host_bytes() is the smallest of
//   * MemAvailable (Windows: the available physical memory);
//   * the room under every memory limit of this process's cgroup and of each ancestor visible under
//     /sys/fs/cgroup (cgroup v2: memory.max and memory.high, each minus usage; cgroup v1:
//     memory.limit_in_bytes minus memory.usage_in_bytes);
//   * the operator's own cap, when one is set (--memory-limit-mib / STRATA_MEMORY_LIMIT_MIB): that many MiB minus
//     what the container uses now - the top visible cgroup's memory.current, or MemTotal - MemAvailable when the
//     cgroup files cannot be read.  For a container whose real limit sits on a parent cgroup it cannot see.
//
// Usage is memory.current as the kernel reports it, less the group's clean file cache, which the kernel gives back at
// memory.high or the limit before it kills anything (cache_credit_from_stat below).  Under a limit below MemTotal (a
// container) every clean page on the evictable file lists counts (active_file + inactive_file) except this process's
// own resident file mappings (the PLE table, mapped model files, the libraries: the engine reads them, so planning their
// RAM for something else would push them out); otherwise, and with STRATA_MEM_CREDIT_INACTIVE=1, only inactive_file
// does, as before.  The lists are list state, not page types
// (cgroup-v2 memory.stat): mlocked pages are on the unevictable list and shmem (the pinned complements, the KV pool)
// is on the anon lists, so neither is ever credited.  A memory.stat that is missing or unparsable gives no credit (it
// does not make the sample unknown).
// Pinned, locked and shared memory stays charged in full: a hard-limit kill is worse than a skipped park.
//
// Unknown telemetry is deliberately distinct from a measured zero.  A limit file that exists but cannot be parsed
// makes the sample unknown (fail closed); a file that is absent (no such controller, not mounted) is ignored.
// Not a reservation: other writers can take the room after the sample.

enum class MemorySource { meminfo, cgroup, flag };

const char* memory_source_name(MemorySource source);

/// One sample.  `available` is the smallest term; `source`, `limit` and `current` describe the term that was the
/// smallest (meminfo: MemTotal and MemTotal - MemAvailable; cgroup: that group's limit and memory.current; flag: the
/// operator's cap and the usage it was measured against).  `mem_available` is MemAvailable by itself (0 if unknown).
struct HostMemoryReading {
    uint64_t available = 0;
    MemorySource source = MemorySource::meminfo;
    uint64_t limit = 0;
    uint64_t current = 0;        ///< memory.current (meminfo: MemTotal - MemAvailable), before the credit
    uint64_t credit = 0;         ///< the clean inactive file cache counted as reclaimable (0 for meminfo)
    uint64_t mem_available = 0;
};

/// The files the sampler reads; the defaults are the real ones (tests point them at a fixture directory).
struct MemoryProbePaths {
    std::string meminfo = "/proc/meminfo";
    std::string self_cgroup = "/proc/self/cgroup";
    std::string cgroup_root = "/sys/fs/cgroup";
    std::string self_status = "/proc/self/status";
    std::string zfs_arcstats = "/proc/spl/kstat/zfs/arcstats";   ///< #5519 (absent without ZFS)
};

/// #5519: the ZFS ARC is kernel memory outside the page cache, so MemAvailable does not count it, yet it shrinks when programs
/// need the RAM (a TrueNAS host: ~60 GB of ARC, MemAvailable 52 GB of 128, the engine sized itself to the 52 and read its experts
/// from the SSD).  The share the ARC gives back is its size above its floor: `size - c_min` from an arcstats text (the kstat
/// "name type data" table); 0 when either line is missing or malformed, or size is at or below c_min.
uint64_t zfs_arc_reclaimable_from_text(const std::string& arcstats);
/// The same from the file (`path`; absent = no ZFS = 0).  Linux only; elsewhere 0.
uint64_t zfs_arc_reclaimable_bytes(const std::string& path = "/proc/spl/kstat/zfs/arcstats");

/// One group's reclaimable file cache from its memory.stat text (v2 names, or v1's total_* names), each less the dirty
/// and writeback pages and never more than `current`:
///   inactive  inactive_file (the rule outside containers, and the earlier rule everywhere);
///   lists     inactive_file + active_file: every clean page the kernel can evict for the group.
/// No inactive_file line, or a malformed inactive / dirty / writeback value: both 0.  A malformed or missing active_file:
/// lists = inactive.
struct CacheCredit { uint64_t inactive = 0; uint64_t lists = 0; };
CacheCredit cache_credit_from_stat(const std::string& stat, uint64_t current, bool v1);

/// STRATA_MEM_CREDIT_INACTIVE=1: the inactive-only credit everywhere (the way back for testing).
bool mem_credit_inactive_only(const char* env_value);

/// The file bytes this process holds locked in RAM (the PLE table when its lock worked; 0 = none).  Locked pages are in
/// RssFile but on the unevictable list, not on the file lists: they are added back to own_evictable_mapped_bytes().
void set_locked_own_file_bytes(uint64_t bytes);
uint64_t locked_own_file_bytes();

/// This process's resident file mappings that sit on the file lists: RssFile from a /proc/self/status text, less the
/// locked bytes above (floor 0).  nullopt when the text has no readable RssFile line.
std::optional<uint64_t> own_evictable_mapped_bytes(const std::string& status_text, uint64_t locked_file_bytes);

/// The credit a cgroup limit gets.  Under a limit below MemTotal (a container: /proc/meminfo is the host's) `lists` less
/// this process's own evictable mappings (`own_mapped`; floor 0); when those cannot be told, `inactive`.  Otherwise
/// (no MemTotal, a limit at or above it, or STRATA_MEM_CREDIT_INACTIVE=1) `inactive`, as before.
uint64_t cache_credit_for_limit(const CacheCredit& credit, uint64_t limit, std::optional<uint64_t> mem_total, bool inactive_only,
                                std::optional<uint64_t> own_mapped);

/// The expert arena's RAM figure (core::detail::host_available_memory: the arena verdict and its wait, the file tier,
/// the CPU share) under a container's cgroup-v2 limit: the room limit - (current - credit), with the credit taken from
/// the same memory.stat arithmetic as above (`lists`: shmem and locked pages are never credited; that figure's `file`
/// counter holds both, and an allocation up to it was OOM-killed with 3 GiB of shmem held) less that figure's own
/// margin min(half the credit, limit / 64).  `applies` is false where the arena figure keeps its earlier rule (no
/// MemTotal, a limit at or above it, STRATA_MEM_CREDIT_INACTIVE=1): the caller then uses
/// detail::cgroup_available_bytes as before.
struct ArenaCgroupRoom { bool applies = false; uint64_t room = 0; uint64_t credit = 0; };
ArenaCgroupRoom arena_cgroup_room(uint64_t limit, uint64_t current, const std::string& stat_text, std::optional<uint64_t> mem_total,
                                  bool inactive_only);
/// The same figure under a cgroup v1 limit (memory.limit_in_bytes, memory.usage_in_bytes and memory.stat's total_* counters).
/// v1's usage_in_bytes charges the whole page cache, and the kernel evicts that cache before it fails an allocation at the limit,
/// so a group that has read a large model through the file cache sits at its limit with RAM to spare (a 171 GiB Docker container
/// on a cgroup v1 host, 111 GiB of model files cached: limit - usage = 0.1 GiB, "only 0.1 GiB of RAM is free").  The credit is
/// total_inactive_file + total_active_file less total_dirty and total_writeback, never more than the usage (shmem and mlocked
/// pages are not on the file lists; v1 counts shmem under total_cache but keeps it on the anon lists), less the margin above
/// (min(half the credit, limit / 64)).  A memory.stat without total_inactive_file gives no credit (the room is limit - usage).
/// `inactive_only` (STRATA_MEM_CREDIT_INACTIVE=1) credits total_inactive_file alone.  `applies` is always true.
ArenaCgroupRoom arena_cgroup_room_v1(uint64_t limit, uint64_t usage, const std::string& stat_text, bool inactive_only);
/// The operator's cap in bytes for the container/cgroup this engine runs in (0 = none).  Set once at start.
void set_memory_limit_bytes(uint64_t bytes);
uint64_t memory_limit_bytes();

/// Linux: reads `paths`.  `explicit_limit` 0 = no operator cap.  nullopt when the RAM cannot be determined.
std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit);

/// The real files (Windows: GlobalMemoryStatusEx; macOS: free, purgeable and reclaimable file pages)
/// and the cap set by set_memory_limit_bytes().
std::optional<HostMemoryReading> sample_host_memory();

std::optional<uint64_t> available_host_bytes();

/// #3493: the conversation cache budget (MiB) --serve uses when --conversation-cache-mib was not given, from the RAM that is available
/// once the model is loaded: 40% of what is left above the parking floor, at most 8192 (four 100K-token agent conversations were
/// parked in 8 GiB in the report), in steps of 256, and 0 (off) when less than 1024 would be left to give.  Unknown telemetry: 0.
inline int64_t auto_conversation_cache_mib(std::optional<uint64_t> available, int64_t min_free_mib) {
    if (!available) return 0;
    const uint64_t avail_mib = *available >> 20;
    const uint64_t floor_mib = min_free_mib > 0 ? static_cast<uint64_t>(min_free_mib) : 0;
    if (avail_mib <= floor_mib) return 0;
    const uint64_t usable_mib = avail_mib - floor_mib;
    const uint64_t capped_usable = std::min<uint64_t>(usable_mib, uint64_t(8192) * 5 / 2 + 512);
    int64_t mib = static_cast<int64_t>(capped_usable * 2 / 5);
    if (mib > 8192) mib = 8192;
    mib -= mib % 256;
    return mib >= 1024 ? mib : 0;
}

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo);

inline bool conversation_memory_admit(std::optional<uint64_t> available,
                                      uint64_t allocation, uint64_t floor) {
    return available && *available >= floor && allocation <= *available - floor;
}

/// #5697: the physical-RAM gate's eviction loop (generate.cpp, park_source).  `admit()` samples the memory reading and
/// says whether the park fits; `available()` is the reading admit() took last (nullopt: unknown); `evict()` drops the
/// oldest parked conversation that may go and returns its bytes (0: none could go).  Evicts until the park fits, at most
/// `max_evictions` entries, and stops at the first eviction whose memory did not show up in the reading: a gain under
/// half of the entry's bytes AND under 64 MiB (the C library kept it, or another process took it).  The field log of
/// #5697: the loop used to go on through every parked conversation, read no change, and refuse anyway with an empty
/// cache.  Now one entry is the most such a gate costs, and the conversations after it stay parked.
/// #2253 (PR by alanthinker, rebasing Arthur031221's #1394): `required` is what admit() wants the reading to show (the park's
/// bytes plus the floor) and `evictable` what every parked conversation that may go holds in all.  When the reading is known
/// and short by more than `evictable`, nothing is evicted: even an empty cache would refuse the park, and the loop above
/// used to empty it first (each eviction showed progress, so the no-progress stop never came).  required 0: no such check.
struct EvictForRam {
    bool fits = false;
    size_t evicted = 0;
    bool no_progress = false;   // stopped because an eviction gave nothing back to the reading
    bool cannot_help = false;   // #2253: short by more than all that may leave; nothing evicted
    uint64_t short_by = 0;      // (with cannot_help) the bytes the reading was short by
};
template <class Admit, class Available, class Evict>
EvictForRam evict_for_ram(Admit admit, Available available, Evict evict, size_t max_evictions, uint64_t required = 0,
                          uint64_t evictable = UINT64_MAX) {
    EvictForRam r;
    r.fits = admit();
    if (!r.fits && required > 0) {
        const std::optional<uint64_t> have = available();
        if (have && *have < required && required - *have > evictable) {
            r.cannot_help = true;
            r.short_by = required - *have;
            return r;
        }
    }
    while (!r.fits && r.evicted < max_evictions) {
        const std::optional<uint64_t> before = available();
        const size_t freed = evict();
        if (freed == 0) break;
        ++r.evicted;
        r.fits = admit();
        const std::optional<uint64_t> after = available();
        if (!r.fits && before && after) {
            const uint64_t gain = *after > *before ? *after - *before : 0;
            if (gain < freed / 2 && gain < (uint64_t(64) << 20)) {
                r.no_progress = true;
                break;
            }
        }
    }
    return r;
}

/// Soft RAM floor for proactive host-memory shrinkage: triggers above the hard parking floor so
/// parked conversation slots and engine buffers are released before Windows pushes into pagefile.sys.
inline uint64_t saturating_add_u64(uint64_t a, uint64_t b) {
    return UINT64_MAX - a < b ? UINT64_MAX : a + b;
}

inline uint64_t host_ram_soft_floor(uint64_t min_free_bytes) {
    if (min_free_bytes == 0) return 0;
    return saturating_add_u64(min_free_bytes, std::min<uint64_t>(uint64_t(512) << 20, min_free_bytes / 4));
}

struct HostRamPressureDecision {
    bool polled = false;
    bool under_pressure = false;
    bool active = false;
};

/// Rate-limited (250 ms) host RAM pressure monitor with recovery hysteresis (256 MiB above soft floor)
/// so conversation parking does not thrash against proactive eviction.
class HostRamPressurePolicy {
public:
    using Clock = std::chrono::steady_clock;

    explicit HostRamPressurePolicy(
        uint64_t floor_bytes = uint64_t(2560) << 20,
        std::chrono::milliseconds poll_interval = std::chrono::milliseconds(250))
        : floor_bytes_(floor_bytes),
          soft_floor_bytes_(host_ram_soft_floor(floor_bytes)),
          recover_bytes_(soft_floor_bytes_ == 0
                             ? 0
                             : saturating_add_u64(soft_floor_bytes_,
                                                  std::min<uint64_t>(uint64_t(256) << 20, floor_bytes / 8))),
          poll_interval_(poll_interval) {}

    uint64_t floor_bytes() const { return floor_bytes_; }
    uint64_t soft_floor_bytes() const { return soft_floor_bytes_; }
    uint64_t recover_bytes() const { return recover_bytes_; }
    bool active() const { return active_; }

    bool should_poll(Clock::time_point now, bool force = false) const {
        if (soft_floor_bytes_ == 0) return false;
        if (force || !has_polled_) return true;
        return now - last_poll_ >= poll_interval_;
    }

    HostRamPressureDecision evaluate(Clock::time_point now, std::optional<uint64_t> available, bool force = false) {
        HostRamPressureDecision d{};
        if (!should_poll(now, force)) {
            d.active = active_;
            return d;
        }
        has_polled_ = true;
        last_poll_ = now;
        d.polled = true;
        if (!available) {
            d.active = active_;
            return d;
        }
        if (*available < soft_floor_bytes_) {
            active_ = true;
        } else if (active_ && *available >= recover_bytes_) {
            active_ = false;
        }
        d.active = active_;
        d.under_pressure = active_ || (*available < soft_floor_bytes_);
        return d;
    }

private:
    uint64_t floor_bytes_ = 0;
    uint64_t soft_floor_bytes_ = 0;
    uint64_t recover_bytes_ = 0;
    std::chrono::milliseconds poll_interval_{250};
    Clock::time_point last_poll_{};
    bool has_polled_ = false;
    bool active_ = false;
};

} // namespace strata::core

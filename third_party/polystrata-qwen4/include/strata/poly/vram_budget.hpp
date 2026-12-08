#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::poly {

inline constexpr uint64_t kDefaultWddmVramFloorBytes = uint64_t(1) << 30;      // 1 GiB WDDM safety floor
inline constexpr uint64_t kDefaultArenaHysteresisBytes = uint64_t(64) << 20;  // 64 MiB hysteresis band
inline constexpr int64_t kDefaultVramPollIntervalMs = 120;                    // rate-limit DXGI/CUDA polls

inline uint64_t vram_saturating_add(uint64_t a, uint64_t b) {
    return std::numeric_limits<uint64_t>::max() - a < b ? std::numeric_limits<uint64_t>::max() : a + b;
}

inline uint64_t vram_saturating_sub(uint64_t a, uint64_t b) {
    return a > b ? (a - b) : 0;
}

inline uint64_t vram_saturating_mul(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    return a > std::numeric_limits<uint64_t>::max() / b ? std::numeric_limits<uint64_t>::max() : a * b;
}

struct VramBudgetConfig {
    uint64_t reserve_bytes = 0;       // ShrinkAndFree / cover() minimum margin
    uint64_t grow_reserve_bytes = 0;  // GrowCache target margin (0 => falls back to reserve_bytes)
    uint64_t wddm_floor_bytes = kDefaultWddmVramFloorBytes;
    uint64_t arena_hysteresis_bytes = kDefaultArenaHysteresisBytes;
    int64_t poll_interval_ms = kDefaultVramPollIntervalMs;
    bool wddm_active = false;
};

struct VramBudgetSnapshot {
    bool dxgi_valid = false;
    uint64_t dxgi_budget_bytes = 0;
    uint64_t dxgi_usage_bytes = 0;
    uint64_t cuda_free_bytes = 0;
    uint64_t vpool_bytes = 0;
    uint64_t kv_step_bytes = 0;
    uint64_t extra_need_bytes = 0;
};

enum class VramPressureAction {
    None,
    Hold,
    ShrinkAndFree,
    GrowCache,
};

struct VramPressureDecision {
    VramPressureAction action = VramPressureAction::None;
    uint64_t effective_margin_bytes = 0;
    uint64_t grow_margin_bytes = 0;
    uint64_t shrink_target_bytes = 0;
    uint64_t vpool_release_bytes = 0;
    uint64_t grow_budget_bytes = 0;
    bool can_cover_need = true;
};

inline VramPressureDecision evaluate_vram_budget(const VramBudgetConfig& cfg, const VramBudgetSnapshot& snap) {
    VramPressureDecision d{};
    const uint64_t base_margin =
        cfg.wddm_active ? std::max(cfg.reserve_bytes, cfg.wddm_floor_bytes) : cfg.reserve_bytes;
    const uint64_t grow_base = cfg.grow_reserve_bytes > 0 ? cfg.grow_reserve_bytes : cfg.reserve_bytes;
    const uint64_t grow_margin = cfg.wddm_active ? std::max(grow_base, cfg.wddm_floor_bytes) : grow_base;
    d.effective_margin_bytes = base_margin;
    d.grow_margin_bytes = grow_margin;

    // Unmapped vpool_ handles are already allocated from CUDA free VRAM, so only the shortfall beyond vpool_bytes
    // reduces cuda_free_bytes; however cuMemMap on Windows WDDM commits into DXGI CurrentUsage up to extra_need_bytes.
    const uint64_t from_vpool = std::min(snap.vpool_bytes, snap.extra_need_bytes);
    const uint64_t cuda_new_need = vram_saturating_sub(snap.extra_need_bytes, from_vpool);

    const uint64_t dxgi_req = vram_saturating_add(
        snap.dxgi_usage_bytes, vram_saturating_add(base_margin, snap.extra_need_bytes));
    const uint64_t dxgi_over = snap.dxgi_valid ? vram_saturating_sub(dxgi_req, snap.dxgi_budget_bytes) : 0;

    const uint64_t cuda_req = vram_saturating_add(base_margin, cuda_new_need);
    const uint64_t cuda_over = vram_saturating_sub(cuda_req, snap.cuda_free_bytes);

    const uint64_t deficit = std::max(dxgi_over, cuda_over);
    if (deficit > 0) {
        d.action = VramPressureAction::ShrinkAndFree;
        d.shrink_target_bytes = deficit;
        const uint64_t releasable_vpool = vram_saturating_sub(snap.vpool_bytes, from_vpool);
        d.vpool_release_bytes = std::min(releasable_vpool, deficit);
        d.can_cover_need = false;
        return d;
    }

    d.can_cover_need = true;
    const uint64_t slack = vram_saturating_mul(2, snap.kv_step_bytes);
    const uint64_t keep_with_slack = vram_saturating_add(grow_margin, slack);

    const uint64_t dxgi_headroom =
        snap.dxgi_valid ? vram_saturating_sub(snap.dxgi_budget_bytes,
                                              vram_saturating_add(snap.dxgi_usage_bytes, keep_with_slack))
                        : std::numeric_limits<uint64_t>::max();
    const uint64_t cuda_available = vram_saturating_add(snap.cuda_free_bytes, snap.vpool_bytes);
    const uint64_t cuda_headroom = vram_saturating_sub(cuda_available, keep_with_slack);
    const uint64_t headroom = std::min(dxgi_headroom, cuda_headroom);

    if (headroom >= cfg.arena_hysteresis_bytes && cfg.arena_hysteresis_bytes > 0) {
        d.action = VramPressureAction::GrowCache;
        d.grow_budget_bytes = headroom;
    } else if (headroom > 0 && cfg.arena_hysteresis_bytes == 0) {
        d.action = VramPressureAction::GrowCache;
        d.grow_budget_bytes = headroom;
    } else {
        d.action = VramPressureAction::Hold;
    }
    return d;
}

class VramBudgetRateLimiter {
public:
    explicit VramBudgetRateLimiter(int64_t poll_interval_ms = kDefaultVramPollIntervalMs)
        : poll_interval_ms_(std::max<int64_t>(poll_interval_ms, 0)) {}

    bool should_poll(int64_t now_ms, size_t cur_kv_step_bytes, bool force = false) const {
        if (force || last_poll_ms_ < 0) return true;
        if (cur_kv_step_bytes > last_kv_step_bytes_) return true;
        if (now_ms < last_poll_ms_) return true;
        return (now_ms - last_poll_ms_) >= poll_interval_ms_;
    }

    void record_poll(int64_t now_ms, size_t cur_kv_step_bytes, const VramBudgetSnapshot& snap) {
        last_poll_ms_ = now_ms;
        last_kv_step_bytes_ = cur_kv_step_bytes;
        last_snapshot_ = snap;
    }

    const VramBudgetSnapshot& last_snapshot() const { return last_snapshot_; }

    void reset() {
        last_poll_ms_ = -1;
        last_kv_step_bytes_ = 0;
        last_snapshot_ = VramBudgetSnapshot{};
    }

private:
    int64_t poll_interval_ms_ = kDefaultVramPollIntervalMs;
    int64_t last_poll_ms_ = -1;
    size_t last_kv_step_bytes_ = 0;
    VramBudgetSnapshot last_snapshot_{};
};

struct KvStepEntry {
    size_t bytes = 0;
    int per = 1;
};

inline size_t compute_kv_step_bytes(int64_t grow_rows, size_t align_bytes, const std::vector<KvStepEntry>& entries) {
    if (grow_rows <= 0 || entries.empty()) return 0;
    const size_t unit = align_bytes > 0 ? align_bytes : 1;
    size_t total = 0;
    for (const KvStepEntry& e : entries) {
        if (e.bytes == 0 || e.per <= 0) continue;
        const uint64_t g = static_cast<uint64_t>(grow_rows);
        const uint64_t p = static_cast<uint64_t>(e.per);
        const uint64_t chunks_u64 = (g - 1) / p + 1;
        const size_t chunks = chunks_u64 > std::numeric_limits<size_t>::max()
                                  ? std::numeric_limits<size_t>::max()
                                  : static_cast<size_t>(chunks_u64);
        const size_t raw = chunks > std::numeric_limits<size_t>::max() / e.bytes
                               ? std::numeric_limits<size_t>::max()
                               : chunks * e.bytes;
        const size_t rem = raw % unit;
        const size_t aligned = rem == 0 ? raw
                                        : (raw > std::numeric_limits<size_t>::max() - (unit - rem)
                                               ? std::numeric_limits<size_t>::max()
                                               : raw + (unit - rem));
        total = std::numeric_limits<size_t>::max() - total < aligned ? std::numeric_limits<size_t>::max()
                                                                     : total + aligned;
    }
    return total;
}

}  // namespace strata::poly

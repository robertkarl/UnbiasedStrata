#include "strata/poly/vram_budget.hpp"

#include <cstdio>
#include <limits>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

void test_wddm_floor_and_reserve() {
    VramBudgetConfig wddm_cfg{};
    wddm_cfg.wddm_active = true;
    wddm_cfg.reserve_bytes = 256 * MiB;
    wddm_cfg.wddm_floor_bytes = 1 * GiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 7500 * MiB;
    snap.dxgi_usage_bytes = 6600 * MiB;   // only 900 MiB under budget (< 1 GiB WDDM floor)
    snap.cuda_free_bytes = 1200 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(wddm_cfg, snap);
    CHECK(d1.effective_margin_bytes == 1 * GiB);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(d1.shrink_target_bytes == 124 * MiB);   // 6600 + 1024 - 7500 = 124 MiB

    // Non-WDDM honors lower 256 MiB reserve without 1 GiB floor.
    VramBudgetConfig linux_cfg = wddm_cfg;
    linux_cfg.wddm_active = false;
    const VramPressureDecision d2 = evaluate_vram_budget(linux_cfg, snap);
    CHECK(d2.effective_margin_bytes == 256 * MiB);
    CHECK(d2.action == VramPressureAction::GrowCache);

    // Explicit reserve above 1 GiB is honored on WDDM.
    VramBudgetConfig large_cfg = wddm_cfg;
    large_cfg.reserve_bytes = 2560 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(large_cfg, snap);
    CHECK(d3.effective_margin_bytes == 2560 * MiB);
    CHECK(d3.action == VramPressureAction::ShrinkAndFree);
    CHECK(d3.shrink_target_bytes == 1660 * MiB);  // 6600 + 2560 - 7500 = 1660 MiB
}

void test_dual_dxgi_and_cuda_constraints_with_vpool() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1 * GiB;
    cfg.wddm_floor_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    // Case 1: DXGI looks fine, but unmapped vpool_ + external alloc pushed cuda_free below 1 GiB.
    VramBudgetSnapshot s1{};
    s1.dxgi_valid = true;
    s1.dxgi_budget_bytes = 7500 * MiB;
    s1.dxgi_usage_bytes = 5500 * MiB;
    s1.cuda_free_bytes = 800 * MiB;
    s1.vpool_bytes = 300 * MiB;
    s1.kv_step_bytes = 32 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(d1.shrink_target_bytes == 224 * MiB);    // 1024 - 800
    CHECK(d1.vpool_release_bytes == 224 * MiB);    // idle vpool handles cover the whole release

    // Case 2: External hog drops dxgi_budget_bytes below dxgi_usage + 1 GiB while vpool_ is empty.
    VramBudgetSnapshot s2{};
    s2.dxgi_valid = true;
    s2.dxgi_budget_bytes = 5900 * MiB;
    s2.dxgi_usage_bytes = 5200 * MiB;
    s2.cuda_free_bytes = 1100 * MiB;
    s2.vpool_bytes = 0;

    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 324 * MiB);    // 5200 + 1024 - 5900 = 324 MiB
    CHECK(d2.vpool_release_bytes == 0);

    // Case 3: cover() extra_need_bytes satisfied by vpool_ without hitting CUDA, while DXGI stays within budget.
    VramBudgetSnapshot s3{};
    s3.dxgi_valid = true;
    s3.dxgi_budget_bytes = 7500 * MiB;
    s3.dxgi_usage_bytes = 6000 * MiB;
    s3.cuda_free_bytes = 1024 * MiB;   // right at 1 GiB floor
    s3.vpool_bytes = 128 * MiB;
    s3.extra_need_bytes = 64 * MiB;

    const VramPressureDecision d3 = evaluate_vram_budget(cfg, s3);
    CHECK(d3.can_cover_need);
    CHECK(d3.action != VramPressureAction::ShrinkAndFree);

    // Case 4: cover() extra_need_bytes breaches DXGI budget even though vpool_ has handles.
    VramBudgetSnapshot s4 = s3;
    s4.dxgi_usage_bytes = 6450 * MiB;  // 6450 + 1024 + 64 = 7538 > 7500
    const VramPressureDecision d4 = evaluate_vram_budget(cfg, s4);
    CHECK(!d4.can_cover_need);
    CHECK(d4.action == VramPressureAction::ShrinkAndFree);
    CHECK(d4.shrink_target_bytes == 38 * MiB);
    CHECK(d4.vpool_release_bytes == 38 * MiB);     // preserves 64 MiB in vpool_ for extra_need_bytes
}

void test_hysteresis_hold_and_grow() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 8000 * MiB;
    snap.dxgi_usage_bytes = 6000 * MiB;
    snap.kv_step_bytes = 32 * MiB;  // slack = 64 MiB
    // keep_with_slack = 1024 + 64 = 1088 MiB
    // With cuda_free = 1120 MiB -> headroom = 32 MiB < 64 MiB hysteresis -> Hold.
    snap.cuda_free_bytes = 1120 * MiB;
    const VramPressureDecision hold = evaluate_vram_budget(cfg, snap);
    CHECK(hold.action == VramPressureAction::Hold);
    CHECK(hold.grow_budget_bytes == 0);

    // With cuda_free = 1200 MiB -> cuda_headroom = 112 MiB, dxgi_headroom = 912 MiB -> GrowCache 112 MiB.
    snap.cuda_free_bytes = 1200 * MiB;
    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.grow_budget_bytes == 112 * MiB);
}

void test_rate_limiter() {
    VramBudgetRateLimiter lim(120);
    CHECK(lim.should_poll(0, 64 * MiB, false));
    VramBudgetSnapshot s{};
    s.cuda_free_bytes = 1500 * MiB;
    lim.record_poll(100, 64 * MiB, s);

    CHECK(!lim.should_poll(150, 64 * MiB, false));   // within 120 ms and same kv_step
    CHECK(lim.should_poll(220, 64 * MiB, false));    // elapsed == 120 ms
    CHECK(lim.should_poll(150, 96 * MiB, false));    // kv_step grew (new batch sequence joined)
    CHECK(lim.should_poll(150, 64 * MiB, true));     // forced poll
}

void test_kv_step_and_overflow_safety() {
    // Non-pool mode (pg_ == 0): caller passes grain_ (e.g. 2 MiB); unit fallback must never divide by zero.
    const std::vector<KvStepEntry> entries = {
        {256 * 1024, 1},   // seq 0 K
        {256 * 1024, 1},   // seq 0 V
        {256 * 1024, 1},   // seq 1 K
        {256 * 1024, 1},   // seq 1 V
    };
    const size_t step = compute_kv_step_bytes(128, 2 * 1024 * 1024, entries);
    // Each entry: 128 * 256 KiB = 32 MiB -> total across 2 sequences = 128 MiB.
    CHECK(step == 128 * 1024 * 1024);
    CHECK(compute_kv_step_bytes(128, 0, {{1024, 1}}) == 128 * 1024);

    // Saturating math near UINT64_MAX must not wrap.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = std::numeric_limits<uint64_t>::max() - 1024;
    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = std::numeric_limits<uint64_t>::max() - 512;
    snap.dxgi_usage_bytes = std::numeric_limits<uint64_t>::max() - 4096;
    snap.cuda_free_bytes = 100 * MiB;
    snap.extra_need_bytes = 4096;
    const VramPressureDecision ov = evaluate_vram_budget(cfg, snap);
    CHECK(ov.action == VramPressureAction::ShrinkAndFree);
    CHECK(!ov.can_cover_need);
    CHECK(ov.shrink_target_bytes > 0);

    // INT64_MAX rows with per=2 must not overflow signed int64_t addition in ceiling division.
    const size_t huge_kv = compute_kv_step_bytes(std::numeric_limits<int64_t>::max(), 1, {KvStepEntry{1, 2}});
    CHECK(huge_kv == (size_t(1) << 62));
}

void test_separate_grow_reserve_honored_over_shrink_cap() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1024 * MiB;        // ShrinkAndFree floor (e.g. kPoolRuntimeCapMib)
    cfg.grow_reserve_bytes = 2560 * MiB;   // Explicit --vram-reserve-mib 2560
    cfg.wddm_floor_bytes = 1024 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    // 1800 MiB free: above 1024 MiB shrink floor, below 2560 MiB grow reserve -> Hold (must NOT steal reserve).
    VramBudgetSnapshot s1{};
    s1.dxgi_valid = true;
    s1.dxgi_budget_bytes = 7500 * MiB;
    s1.dxgi_usage_bytes = 4600 * MiB;  // 2900 MiB DXGI room
    s1.cuda_free_bytes = 1800 * MiB;
    s1.kv_step_bytes = 32 * MiB;
    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.effective_margin_bytes == 1024 * MiB);
    CHECK(d1.grow_margin_bytes == 2560 * MiB);
    CHECK(d1.action == VramPressureAction::Hold);
    CHECK(d1.grow_budget_bytes == 0);

    // 900 MiB free: below 1024 MiB shrink floor -> ShrinkAndFree by 124 MiB.
    VramBudgetSnapshot s2 = s1;
    s2.cuda_free_bytes = 900 * MiB;
    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 124 * MiB);

    // 3000 MiB free and 2900 MiB DXGI room: above 2560 + 64 = 2624 -> GrowCache bounded by min(dxgi, cuda) headroom.
    VramBudgetSnapshot s3 = s1;
    s3.cuda_free_bytes = 3000 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(cfg, s3);
    CHECK(d3.action == VramPressureAction::GrowCache);
    CHECK(d3.grow_margin_bytes == 2560 * MiB);
    CHECK(d3.grow_budget_bytes == 276 * MiB);  // 7500 - 4600 - 2624 = 276 MiB
}

void test_small_card_deadband_avoids_false_panic_shrink() {
    // 8 GB GPU (Linux or Windows) with default 256 MiB load reserve -> keep = 128 MiB, shrink floor = 64 MiB.
    // Post-load CUDA graph captures + cuBLAS workspace (~180 MiB) leave ~76 MiB free: must Hold, not ShrinkAndFree.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 64 * MiB;
    cfg.grow_reserve_bytes = 128 * MiB;
    cfg.wddm_floor_bytes = 64 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot post_graphs{};
    post_graphs.dxgi_valid = true;
    post_graphs.dxgi_budget_bytes = 7200 * MiB;
    post_graphs.dxgi_usage_bytes = 7100 * MiB;   // 100 MiB DXGI room >= 64 MiB floor
    post_graphs.cuda_free_bytes = 76 * MiB;      // 76 MiB >= 64 MiB floor, < 128 + 64 MiB grow
    post_graphs.kv_step_bytes = 16 * MiB;
    const VramPressureDecision d_hold = evaluate_vram_budget(cfg, post_graphs);
    CHECK(d_hold.action == VramPressureAction::Hold);
    CHECK(d_hold.can_cover_need);

    // Genuine external VRAM hog drops cuda_free to 30 MiB -> ShrinkAndFree must still fire immediately.
    VramBudgetSnapshot hog = post_graphs;
    hog.cuda_free_bytes = 30 * MiB;
    const VramPressureDecision d_shrink = evaluate_vram_budget(cfg, hog);
    CHECK(d_shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_shrink.shrink_target_bytes == 34 * MiB);

    // Genuine WDDM DXGI pressure (usage within 20 MiB of budget) -> ShrinkAndFree must still fire before spill.
    VramBudgetSnapshot wddm_hog = post_graphs;
    wddm_hog.dxgi_usage_bytes = 7180 * MiB;
    const VramPressureDecision d_wddm = evaluate_vram_budget(cfg, wddm_hog);
    CHECK(d_wddm.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_wddm.shrink_target_bytes == 44 * MiB);

    // After external hog exits (300 MiB free and DXGI room) -> GrowCache recovers experts.
    VramBudgetSnapshot recovered = post_graphs;
    recovered.dxgi_usage_bytes = 6800 * MiB;
    recovered.cuda_free_bytes = 300 * MiB;
    const VramPressureDecision d_grow = evaluate_vram_budget(cfg, recovered);
    CHECK(d_grow.action == VramPressureAction::GrowCache);
    CHECK(d_grow.grow_budget_bytes == 140 * MiB);   // 300 - (128 + 2*16) = 140 MiB
}

}  // namespace

int main() {
    test_wddm_floor_and_reserve();
    test_dual_dxgi_and_cuda_constraints_with_vpool();
    test_hysteresis_hold_and_grow();
    test_rate_limiter();
    test_kv_step_and_overflow_safety();
    test_separate_grow_reserve_honored_over_shrink_cap();
    test_small_card_deadband_avoids_false_panic_shrink();
    if (failed) {
        std::fprintf(stderr, "poly_vram_budget_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_vram_budget_test: ok\n");
    return 0;
}

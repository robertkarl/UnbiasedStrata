#include "strata/poly/vmm_rollback.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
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

void test_mid_loop_failure_syncs_before_unmap() {
    std::vector<size_t> mapped = {2, 0, 1};
    const std::vector<size_t> prev = mapped;
    std::vector<std::string> events;
    bool threw = false;

    try {
        strata::poly::map_ranges_with_rollback(
            mapped.size(), prev,
            [&](size_t i) {
                if (i == 0) {
                    mapped[0] += 2;
                    events.push_back("map_0");
                } else if (i == 1) {
                    mapped[1] += 1;
                    events.push_back("map_1_partial");
                    events.push_back("fail_1");
                    throw std::runtime_error("no VRAM for the attention cache");
                } else {
                    events.push_back("map_2_unexpected");
                }
            },
            [&]() { events.push_back("sync"); },
            [&](size_t i, size_t p) {
                if (mapped[i] > p) {
                    mapped[i] = p;
                    events.push_back("unmap_" + std::to_string(i));
                }
            });
    } catch (const std::runtime_error&) {
        threw = true;
    }

    CHECK(threw);
    CHECK(mapped == prev);
    CHECK(events.size() == 6);
    if (events.size() == 6) {
        CHECK(events[0] == "map_0");
        CHECK(events[1] == "map_1_partial");
        CHECK(events[2] == "fail_1");
        CHECK(events[3] == "sync");
        CHECK(events[4] == "unmap_0");
        CHECK(events[5] == "unmap_1");
    }
}

void test_sync_error_does_not_abort_unmap() {
    std::vector<size_t> mapped = {0, 0};
    const std::vector<size_t> prev = {0, 0};
    int sync_calls = 0;
    int simulated_err = 0;
    int unmap_calls = 0;
    bool threw = false;

    try {
        strata::poly::map_ranges_with_rollback(
            mapped.size(), prev,
            [&](size_t i) {
                mapped[i] += 1;
                if (i == 1) throw std::runtime_error("OOM");
            },
            [&]() {
                ++sync_calls;
                simulated_err = 700;   // simulate non-zero stream sync status cleared before unmap
                simulated_err = 0;
            },
            [&](size_t i, size_t p) {
                if (mapped[i] > p) {
                    mapped[i] = p;
                    ++unmap_calls;
                }
            });
    } catch (const std::runtime_error&) {
        threw = true;
    }

    CHECK(threw);
    CHECK(sync_calls == 1);
    CHECK(simulated_err == 0);
    CHECK(unmap_calls == 2);
    CHECK(mapped == prev);
}

void test_success_path_skips_sync_and_unmap() {
    std::vector<size_t> mapped = {1, 2};
    const std::vector<size_t> prev = mapped;
    int sync_calls = 0;
    int unmap_calls = 0;

    strata::poly::map_ranges_with_rollback(
        mapped.size(), prev, [&](size_t i) { mapped[i] += 3; }, [&]() { ++sync_calls; },
        [&](size_t, size_t) { ++unmap_calls; });

    CHECK(sync_calls == 0);
    CHECK(unmap_calls == 0);
    CHECK(mapped[0] == 4);
    CHECK(mapped[1] == 5);
}

}  // namespace

int main() {
    test_mid_loop_failure_syncs_before_unmap();
    test_sync_error_does_not_abort_unmap();
    test_success_path_skips_sync_and_unmap();
    if (failed) {
        std::fprintf(stderr, "poly_cover_rollback_order_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("poly_cover_rollback_order_test: OK\n");
    return 0;
}

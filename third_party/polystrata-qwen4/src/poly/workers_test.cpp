// src/poly/workers_test.cpp - Workers: every task of a batch runs once, and a task that shares out work of its
// own comes back.  The rest of cpu_experts.cpp needs ggml, so CMake builds this: poly_workers_test.
#include "cpu_experts.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using strata::poly::Workers;

int main() {
    // a pool that waits for itself never comes back: the test says so instead of standing still
    std::atomic<bool> done{false};
    std::thread watch([&] {
        for (int i = 0; i < 300 && !done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!done.load()) {
            std::fprintf(stderr, "FAIL: the pool did not come back in 30 s\n");
            std::_Exit(1);
        }
    });
    // --pin-workers: the CPU lists and the order auto gives the workers
    {
        using strata::poly::CpuSlot;
        std::vector<int> v;
        const auto list_is = [&](const char* text, std::vector<int> want) {
            const bool ok = strata::poly::parse_cpu_list(text, v);
            if (want.empty() ? ok : (!ok || v != want)) {
                std::fprintf(stderr, "FAIL: parse_cpu_list(\"%s\")\n", text);
                std::_Exit(1);
            }
        };
        list_is("0", {0});
        list_is("2,4,6-9", {2, 4, 6, 7, 8, 9});
        list_is("12-19", {12, 13, 14, 15, 16, 17, 18, 19});
        list_is("", {});
        list_is("3-1", {});
        list_is("1,,2", {});
        list_is("1,", {});
        list_is("a", {});
        // an i9-12900H: P-cores 0-5 with two threads each (CPUs 2c, 2c+1), E-cores 12-19 (core ids 8-15)
        std::vector<CpuSlot> h;
        for (int c = 0; c < 12; ++c) h.push_back({c, c / 2, false});
        for (int c = 12; c < 20; ++c) h.push_back({c, c - 4, true});
        const std::vector<int> want = {2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 3, 5, 7, 9, 11, 0, 1};
        if (strata::poly::worker_cpu_order(h) != want) {
            std::fprintf(stderr, "FAIL: worker_cpu_order on a hybrid CPU\n");
            std::_Exit(1);
        }
        // eight cores of two threads whose numbers go 0-7 then 8-15 for the second threads (as AMD's do)
        std::vector<CpuSlot> a;
        for (int c = 0; c < 16; ++c) a.push_back({c, c % 8, false});
        const std::vector<int> want_a = {1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 0, 8};
        if (strata::poly::worker_cpu_order(a) != want_a) {
            std::fprintf(stderr, "FAIL: worker_cpu_order on a CPU of one kind\n");
            std::_Exit(1);
        }
        if (!strata::poly::worker_cpu_order({}).empty()) {
            std::fprintf(stderr, "FAIL: worker_cpu_order of no CPUs\n");
            std::_Exit(1);
        }
    }
    Workers pool(8);
#if defined(__linux__)
    if (pool.pin(strata::poly::worker_cpu_order(strata::poly::cpu_slots())) != 7) {
        std::fprintf(stderr, "FAIL: Workers::pin\n");
        std::_Exit(1);
    }
#endif
    int checks = 0;
    for (int round = 0; round < 2000; ++round) {
        std::atomic<int> outer{0}, inner{0};
        pool.run(16, [&](int) {
            outer.fetch_add(1);
            pool.run(4, [&](int) { inner.fetch_add(1); });
        });
        if (outer.load() != 16 || inner.load() != 64) {
            std::fprintf(stderr, "FAIL: round %d ran %d of 16 tasks and %d of 64 of theirs\n", round, outer.load(),
                         inner.load());
            done.store(true);
            watch.join();
            return 1;
        }
        checks += 2;
    }
    done.store(true);
    watch.join();
    std::printf("workers_test: %d checks passed\n", checks);
    return 0;
}

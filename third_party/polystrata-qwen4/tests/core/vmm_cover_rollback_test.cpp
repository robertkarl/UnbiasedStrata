#include "strata/core/vmm.hpp"
#include "strata/poly/vmm_rollback.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using strata::core::VmmChunk;
using strata::core::VmmRange;

namespace {

int fails = 0;
#define CHECK(c)                                                                             \
    do {                                                                                     \
        if (!(c)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                \
            ++fails;                                                                         \
        }                                                                                    \
    } while (0)

}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess || !strata::core::vmm_available()) {
        std::printf("vmm_cover_rollback_test: no CUDA device with virtual memory - skipped\n");
        return 77;
    }

    const uint64_t G = strata::core::vmm_granularity();
    CHECK(G >= 4096);

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("vmm_cover_rollback_test: cudaStreamCreateWithFlags failed - skipped\n");
        return 77;
    }

    // Pool of 4 chunks (8 MiB on 2 MiB-granularity GPUs).
    std::vector<VmmChunk> vpool;
    for (int i = 0; i < 4; ++i) {
        VmmChunk h = strata::core::vmm_chunk_new();
        if (h == 0) {
            for (VmmChunk x : vpool) strata::core::vmm_chunk_free(x);
            cudaStreamDestroy(st);
            std::printf("vmm_cover_rollback_test: insufficient free VRAM for 4 chunks - skipped\n");
            return 77;
        }
        vpool.push_back(h);
    }

    VmmRange kv[2];
    CHECK(kv[0].reserve(3 * G));
    CHECK(kv[1].reserve(3 * G));

    const std::vector<size_t> prev_mapped = {0, 0};
    bool threw_kv_oom = false;

    try {
        strata::poly::map_ranges_with_rollback(
            2, prev_mapped,
            [&](size_t i) {
                for (int64_t c = 0; c < 3; ++c) {
                    if (vpool.empty()) {
                        throw std::runtime_error("no VRAM for the attention cache");
                    }
                    const bool ok = kv[i].map_range(c, c + 1, [&]() {
                        VmmChunk h = vpool.back();
                        vpool.pop_back();
                        return h;
                    });
                    if (!ok) {
                        throw std::runtime_error("vmm map_range failed");
                    }
                    // Queue async zeroing on st, mirroring Engine::zero_vram().
                    const cudaError_t me = cudaMemsetAsync(kv[i].base() + (uint64_t) c * G, 0, (size_t) G, st);
                    if (me != cudaSuccess) {
                        throw std::runtime_error("cudaMemsetAsync failed");
                    }
                }
            },
            [&]() {
                (void) cudaStreamSynchronize(st);
                (void) cudaGetLastError();
            },
            [&](size_t i, size_t prev) {
                for (int64_t c = kv[i].chunks() - 1; c >= (int64_t) prev; --c) {
                    if (kv[i].mapped(c)) {
                        VmmChunk h = kv[i].unmap(c);
                        if (h != 0) vpool.push_back(h);
                    }
                }
            });
    } catch (const std::runtime_error&) {
        threw_kv_oom = true;
    }

    CHECK(threw_kv_oom);
    CHECK(vpool.size() == 4);
    CHECK(kv[0].mapped_count() == 0);
    CHECK(kv[1].mapped_count() == 0);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    CHECK(cudaGetLastError() == cudaSuccess);

    // Re-map one handle and verify CUDA context & stream remain healthy with no Use-After-Unmap fault.
    CHECK(kv[0].map_range(0, 1, [&]() {
        VmmChunk h = vpool.back();
        vpool.pop_back();
        return h;
    }));
    CHECK(cudaMemsetAsync(kv[0].base(), 0xA5, (size_t) G, st) == cudaSuccess);
    std::vector<uint8_t> host_buf(4096, 0);
    CHECK(cudaMemcpyAsync(host_buf.data(), kv[0].base() + (G - host_buf.size()), host_buf.size(),
                          cudaMemcpyDeviceToHost, st) == cudaSuccess);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    CHECK(cudaGetLastError() == cudaSuccess);
    bool bytes_ok = true;
    for (uint8_t b : host_buf) bytes_ok = bytes_ok && (b == 0xA5);
    CHECK(bytes_ok);

    VmmChunk back = kv[0].unmap(0);
    if (back != 0) vpool.push_back(back);
    kv[0].release();
    kv[1].release();
    for (VmmChunk h : vpool) strata::core::vmm_chunk_free(h);
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    CHECK(cudaGetLastError() == cudaSuccess);

    if (fails) {
        std::fprintf(stderr, "vmm_cover_rollback_test: %d failed\n", fails);
        return 1;
    }
    std::printf("vmm_cover_rollback_test: ok\n");
    return 0;
}

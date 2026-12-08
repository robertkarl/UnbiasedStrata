// gemm_iq_f16_grouped on NVFP4 experts (prompt products of Inkling 2: gate|up K = 2,304, down K = 1,152) against a host
// product of ggml's own to_float values and the same fp16 activations.  Both kernels take this call: the WMMA tile of
// 128 weight rows x up to 256 sorted rows (the default) and, with STRATA_PF_WMMA2=1, the 128 x 64 tile; the CTest entries
// run it once each.  The experts have 0, 1, 63, 64, 65, 200 and 257 rows: the empty one, the partial tiles, the chunk edge.
// The weights are exact in fp16 and the sums are FP32, so only the order of the sums differs from the host's double: the
// allowed difference is a few FP32 roundings of the largest partial sum.  Exit 77 without a card.
#include "strata/kernels/iq_kernels.hpp"
#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// one problem: n_experts experts of n_out rows x K, rows[e] sorted rows each; returns the number of wrong values
int run(int K, const std::vector<int>& rows, std::mt19937& rng) {
    constexpr int kOut = 256;
    const int ne = (int) rows.size();
    const auto ty = GGML_TYPE_NVFP4;
    const size_t rb = ggml_row_size(ty, K), eb = rb * kOut;
    std::normal_distribution<float> normal(0.f, 1.f);

    std::vector<float> w((size_t) kOut * K);
    std::vector<uint8_t> q(eb * ne);
    std::vector<float> wf((size_t) ne * kOut * K);
    ggml_quantize_init(ty);
    for (int e = 0; e < ne; ++e) {
        for (auto& v : w) v = normal(rng) * 0.05f * (1.f + (float) (e % 3));
        ggml_quantize_chunk(ty, w.data(), q.data() + eb * e, 0, kOut, K, nullptr);
        ggml_get_type_traits(ty)->to_float(q.data() + eb * e, wf.data() + (size_t) e * kOut * K, (int64_t) kOut * K);
    }
    std::vector<int32_t> bounds(ne + 1, 0);
    int max_rows = 0;
    for (int e = 0; e < ne; ++e) {
        bounds[e + 1] = bounds[e] + rows[e];
        if (rows[e] > max_rows) max_rows = rows[e];
    }
    const int total = bounds[ne];
    std::vector<__half> x((size_t) total * K);
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = __float2half(normal(rng));
        xf[i] = __half2float(x[i]);
    }

    void *dw = nullptr, *dx = nullptr, *dy = nullptr, *db = nullptr;
    std::vector<float> y((size_t) total * kOut, -1.f);
    if (!ok(cudaMalloc(&dw, q.size()), "malloc w") || !ok(cudaMalloc(&dx, x.size() * 2), "malloc x") ||
        !ok(cudaMalloc(&dy, y.size() * 4), "malloc y") || !ok(cudaMalloc(&db, bounds.size() * 4), "malloc bounds") ||
        !ok(cudaMemcpy(dw, q.data(), q.size(), cudaMemcpyHostToDevice), "copy w") ||
        !ok(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "copy x") ||
        !ok(cudaMemcpy(db, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "copy bounds") ||
        !ok(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice), "copy y"))
        return 1000000;
    if (!strata::kernels::gemm_iq_f16_grouped((int) ty, dw, eb, kOut, K, dx, K, (const int32_t*) db, ne, max_rows, (float*) dy, kOut,
                                              nullptr)) {
        std::printf("K %d: gemm_iq_f16_grouped refused the call\n", K);
        return 1000000;
    }
    if (!ok(cudaDeviceSynchronize(), "sync") || !ok(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "copy out"))
        return 1000000;
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(db);

    long long wrong = 0, first = -1;
    double worst = 0;
    for (int e = 0; e < ne; ++e) {
        for (int r = bounds[e]; r < bounds[e + 1]; ++r) {
            for (int n = 0; n < kOut; ++n) {
                double ref = 0, mag = 0;
                const float* wr = wf.data() + ((size_t) e * kOut + n) * K;
                const float* xr = xf.data() + (size_t) r * K;
                for (int k = 0; k < K; ++k) {
                    const double p = (double) wr[k] * xr[k];
                    ref += p;
                    mag += std::fabs(p);
                }
                const double got = y[(size_t) r * kOut + n], d = std::fabs(got - ref);
                const double room = 1e-5 * mag + 1e-6;   // FP32 sums of K terms
                if (d > worst) worst = d;
                if (!(d <= room)) {
                    if (first < 0) first = (long long) r * kOut + n;
                    ++wrong;
                }
            }
        }
    }
    uint64_t hash = 1469598103934665603ull;   // FNV-1a of the output's bits: equal between two runs = bit for bit equal
    for (float v : y) {
        uint32_t b;
        std::memcpy(&b, &v, 4);
        hash = (hash ^ b) * 1099511628211ull;
    }
    std::printf("K %4d: %d experts, %d rows: %s  worst |diff| %.3g  bits %016llx", K, ne, total, wrong ? "WRONG" : "ok   ", worst,
                (unsigned long long) hash);
    if (wrong) std::printf("  %lld values wrong, first at row %lld, column %lld", wrong, first / kOut, first % kOut);
    std::printf("\n");
    return wrong ? 1 : 0;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::puts("gemm_nvfp4_grouped_test: no card, skipped");
        return 77;
    }
    const char* w2 = std::getenv("STRATA_PF_WMMA2");
    std::printf("STRATA_PF_WMMA2=%s\n", w2 ? w2 : "(unset)");
    std::mt19937 rng(4321);
    int bad = 0;
    bad += run(2304, {0, 1, 63, 64, 65, 200, 257}, rng);
    bad += run(1152, {0, 1, 63, 64, 65, 200, 257}, rng);
    bad += run(1152, {128, 128, 128, 128}, rng);
    ggml_quantize_free();
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

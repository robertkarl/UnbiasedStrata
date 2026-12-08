// src/poly/basinkv_test.cu - Comprehensive GPU unit tests for BasinKV (CUDA & HIP).
// Exits with code 77 (CTest SKIP) when no GPU is available.
#include "basinkv.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_failures = 0;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Reference orthonormal Walsh-Hadamard transform on host (FP64) matching basinkv.cu's block-64/32 butterfly
void fwht_block_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

void wht_forward_f64(const std::vector<double>& in, const std::vector<float>& signs, std::vector<double>& out) {
    const int D = static_cast<int>(in.size());
    out.resize(D);
    for (int i = 0; i < D; ++i) out[i] = in[i] * static_cast<double>(signs[i]);
    if (D == 64 || D == 128 || D == 256 || D == 512) {
        // Matches basinkv.cu: 64-wide block WHT per tile, OR full power-of-2? Check basinkv.cu!
        // In basinkv.cu, warp WHT runs full power-of-2 for 64/128/256/512 and 64-wide tiles for 192/320.
        fwht_block_f64(out.data(), D);
    } else {
        for (int off = 0; off < D; off += 64) fwht_block_f64(out.data() + off, 64);
    }
}

// Verify strict bijection & valid ranges of page tables
void verify_page_table_invariants(BasinKvPool& pool, int32_t layer, const char* label) {
    const auto& cfg = pool.config();
    const int32_t H = cfg.n_head_kv;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();
    const int32_t sl = pool.seq_len(layer);
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(layer, g2c, c2g);

    for (int32_t h = 0; h < H; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * W;
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        for (int32_t s = 0; s < W; ++s) {
            int32_t b = g[s];
            if (b != -1) {
                if (b < 0 || b >= M || c[b] != s) {
                    std::fprintf(stderr, "FAIL [%s]: g2c[%d][%d]=%d but c2g[%d][%d]=%d\n",
                                 label, h, s, b, h, b, (b >= 0 && b < M) ? c[b] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        for (int32_t b = 0; b < M; ++b) {
            int32_t s = c[b];
            if (s != -1) {
                if (s < 0 || s >= W || g[s] != b) {
                    std::fprintf(stderr, "FAIL [%s]: c2g[%d][%d]=%d but g2c[%d][%d]=%d\n",
                                 label, h, b, s, h, s, (s >= 0 && s < W) ? g[s] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        // Zero-hole check in sparse steady state: every slot 0..W-1 must be occupied!
        if (sl > cfg.resident_tokens()) {
            for (int32_t s = 0; s < W; ++s) {
                if (g[s] < 0) {
                    std::fprintf(stderr, "FAIL [%s]: hole at head=%d slot=%d (seq_len=%d)\n", label, h, s, sl);
                    ++g_failures;
                    return;
                }
            }
            for (int32_t s = 0; s < cfg.sink_blocks; ++s) {
                if (g[s] != s) {
                    std::fprintf(stderr, "FAIL [%s]: sink slot %d corrupted (%d)\n", label, s, g[s]);
                    ++g_failures;
                    return;
                }
            }
        }
    }
}

// ---- Test 1: Quest INT8 outward rounding exactness + Shrunk-Box scoring parity ----
void test_quest_index_and_scoring() {
    std::printf("Test 1: Quest INT8 outward rounding & Shrunk-Box scoring parity...\n");
    for (int D : {128, 256}) {
        for (float alpha : {0.25f, 1.0f}) {
            BasinKvConfig cfg;
            cfg.n_layers = 1;
            cfg.n_head_q = 16;
            cfg.n_head_kv = 2;
            cfg.head_dim = D;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 10;
            cfg.local_blocks = 4;
            cfg.max_seq_len = 512;
            cfg.quest_alpha = alpha;
            cfg.index_mode = BasinIndexMode::kQuestInt8;
            cfg.host_quant = BasinHostQuant::kInt8;

            BasinKvPool pool;
            pool.init(cfg);

            std::mt19937 rng(12345 + D * 7 + (alpha < 0.5f ? 1 : 2));
            std::normal_distribution<float> nd(0.0f, 1.5f);
            const int32_t seq_len = 480;   // 30 full blocks
            const int32_t Hk = cfg.n_head_kv;
            const int32_t Hq = cfg.n_head_q;
            std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
            std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
            for (size_t i = 0; i < h_k.size(); ++i) {
                h_k[i] = nd(rng);
                h_v[i] = nd(rng);
            }
            // Inject adversarial values in block 5: near-zero, identical, large magnitude
            for (int t = 0; t < 16; ++t) {
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 0] = 1e-4f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 1] = -42.5f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 2] = (t == 7) ? 31.25f : -0.001f;
            }

            float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
            check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t1 dk");
            check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t1 dv");
            check_cuda(cudaMalloc(&d_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t1 dq");
            check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t1 ds");
            check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d k");
            check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d v");

            pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
            check_cuda(cudaDeviceSynchronize(), "t1 sync prefill");

            // Read back Quest INT8 bounds and verify STRICT outward rounding vs FP16-rounded K!
            std::vector<int8_t> qmin, qmax;
            std::vector<float> smin, smax;
            pool.read_quest_index(0, qmin, qmax, smin, smax);
            const int32_t M = cfg.max_blocks();
            const int32_t n_blks = seq_len / cfg.block_size;
            int bound_violations = 0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = 0; b < n_blks; ++b) {
                    const int64_t bidx = static_cast<int64_t>(h) * M + b;
                    const float smn = smin[bidx], smx = smax[bidx];
                    for (int32_t d = 0; d < D; ++d) {
                        float mn = std::numeric_limits<float>::infinity();
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int32_t t = 0; t < cfg.block_size; ++t) {
                            float orig = h_k[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D + d];
                            float f16 = __half2float(__float2half(orig));
                            mn = std::min(mn, f16);
                            mx = std::max(mx, f16);
                        }
                        const float rmin = static_cast<float>(qmin[bidx * D + d]) * smn;
                        const float rmax = static_cast<float>(qmax[bidx * D + d]) * smx;
                        if (rmin > mn + 1e-6f || rmax < mx - 1e-6f) ++bound_violations;
                    }
                }
            }
            expect_true(bound_violations == 0, "Quest INT8 outward rounding has zero violations");

            // Score query on GPU and compare against exact FP64 Shrunk-Box reference using the sealed bounds
            std::vector<float> h_q(static_cast<size_t>(Hq) * D);
            for (float& x : h_q) x = nd(rng);
            check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d q");
            pool.score_layer_f32(0, d_q, d_scores);
            check_cuda(cudaDeviceSynchronize(), "t1 score sync");

            std::vector<float> gpu_scores(static_cast<size_t>(Hk) * M);
            check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t1 d2h s");

            const int32_t elig_start = cfg.sink_blocks;
            const int32_t elig_end = n_blks - cfg.local_blocks;
            const int32_t G = Hq / Hk;
            double max_err = 0.0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = elig_start; b < elig_end; ++b) {
                    const int64_t bidx = static_cast<int64_t>(h) * M + b;
                    double best = -std::numeric_limits<double>::infinity();
                    for (int32_t g = 0; g < G; ++g) {
                        const float* qp = h_q.data() + static_cast<size_t>(h * G + g) * D;
                        double acc_max = 0.0, acc_min = 0.0;
                        for (int32_t d = 0; d < D; ++d) {
                            double qv = qp[d];
                            double qa = std::fabs(qv);
                            double wp = 0.5 * (qv + static_cast<double>(alpha) * qa);
                            double wm = 0.5 * (qv - static_cast<double>(alpha) * qa);
                            acc_max += wp * static_cast<double>(qmax[bidx * D + d]);
                            acc_min += wm * static_cast<double>(qmin[bidx * D + d]);
                        }
                        double sc = acc_max * static_cast<double>(smax[bidx]) + acc_min * static_cast<double>(smin[bidx]);
                        best = std::max(best, sc);
                    }
                    double err = std::fabs(static_cast<double>(gpu_scores[bidx]) - best);
                    max_err = std::max(max_err, err);
                }
            }
            expect_true(max_err < 1e-3, "Quest shrunk-box GPU score matches FP64 reference");

            cudaFree(d_scores);
            cudaFree(d_q);
            cudaFree(d_v);
            cudaFree(d_k);
        }
    }
}

// ---- Test 2: SphereIndex INT4 WHT sealing & scoring parity ----
void test_sphere_index_and_scoring() {
    std::printf("Test 2: SphereIndex INT4 WHT sealing & scoring parity (D=64, 128, 256, 512)...\n");
    for (int D : {64, 128, 256, 512}) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = D;
        cfg.rope_dim = std::min(64, D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.sphere_beta = 0.10f;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);

        std::mt19937 rng(777 + D);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int32_t seq_len = 480;
        const int32_t Hk = cfg.n_head_kv;
        const int32_t Hq = cfg.n_head_q;
        std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        // Plant an aligned needle block at block 10 so query clearly ranks it #1
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_q) x = nd(rng);
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    h_k[(static_cast<size_t>(10 * cfg.block_size + t) * Hk + h) * D + d] =
                        3.5f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t2 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t2 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t2 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t2 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d q");

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        pool.score_layer_f32(0, d_q, d_scores);
        check_cuda(cudaDeviceSynchronize(), "t2 sync");

        std::vector<uint8_t> packed;
        std::vector<float> scales;
        std::vector<uint16_t> radii_f16;
        pool.read_sphere_index(0, packed, scales, radii_f16);
        std::vector<float> gpu_scores(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h");

        // Verify planted needle block 10 is strict argmax on every KV head
        const int32_t M = cfg.max_blocks();
        const int32_t elig_start = cfg.sink_blocks;
        const int32_t elig_end = (seq_len / cfg.block_size) - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_blk = -1;
            float best_sc = -std::numeric_limits<float>::infinity();
            for (int32_t b = elig_start; b < elig_end; ++b) {
                float sc = gpu_scores[static_cast<size_t>(h) * M + b];
                if (sc > best_sc) { best_sc = sc; best_blk = b; }
            }
            expect_true(best_blk == 10, "SphereIndex ranks planted needle block #1");
        }

        // Verify SphereIndex score matches FP64 reference reconstructed from packed WHT-INT4 centroid + radii
        std::vector<float> signs;
        basinkv_generate_wht_signs(D, cfg.wht_seed, signs);
        const int32_t G = Hq / Hk;
        double max_err = 0.0;
        for (int32_t h = 0; h < Hk; ++h) {
            std::vector<std::vector<double>> q_rot(G);
            std::vector<double> qn_rope(G, 0.0), qn_nope(G, 0.0);
            for (int32_t g = 0; g < G; ++g) {
                std::vector<double> qd(D);
                for (int32_t d = 0; d < D; ++d) {
                    qd[d] = h_q[static_cast<size_t>(h * G + g) * D + d];
                    if (d < cfg.effective_rope_dim()) qn_rope[g] += qd[d] * qd[d];
                    else qn_nope[g] += qd[d] * qd[d];
                }
                qn_rope[g] = std::sqrt(qn_rope[g]);
                qn_nope[g] = std::sqrt(qn_nope[g]);
                wht_forward_f64(qd, signs, q_rot[g]);
            }
            for (int32_t b = elig_start; b < elig_end; ++b) {
                const int64_t bidx = static_cast<int64_t>(h) * M + b;
                const double sc_scale = scales[bidx];
                const double r_rope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 0]));
                const double r_nope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 1]));
                double best = -std::numeric_limits<double>::infinity();
                for (int32_t g = 0; g < G; ++g) {
                    double dot = 0.0;
                    for (int32_t p = 0; p < D / 2; ++p) {
                        uint8_t byte = packed[bidx * (D / 2) + p];
                        int lo = static_cast<int>(byte & 0x0Fu) - 8;
                        int hi = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                        dot += q_rot[g][2 * p] * static_cast<double>(lo) + q_rot[g][2 * p + 1] * static_cast<double>(hi);
                    }
                    double val = dot * sc_scale + static_cast<double>(cfg.sphere_beta) * (qn_rope[g] * r_rope + qn_nope[g] * r_nope);
                    best = std::max(best, val);
                }
                max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - best));
            }
        }
        expect_true(max_err < 1e-2, "SphereIndex GPU score matches FP64 WHT-INT4 reference");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection ----
void test_topk_successor_eviction() {
    std::printf("Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 6;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = true;

    BasinKvPool pool;
    pool.init(cfg);

    // Prefill 640 tokens (40 blocks: sink [0..1], eligible [2..35], local [36..39])
    const int32_t seq_len = 640;
    std::vector<float> zeros(static_cast<size_t>(seq_len) * cfg.n_head_kv * cfg.head_dim, 0.25f);
    float *d_k = nullptr, *d_v = nullptr, *d_scores = nullptr;
    check_cuda(cudaMalloc(&d_k, zeros.size() * sizeof(float)), "t3 dk");
    check_cuda(cudaMalloc(&d_v, zeros.size() * sizeof(float)), "t3 dv");
    check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(cfg.n_head_kv) * cfg.max_blocks() * sizeof(float)), "t3 ds");
    check_cuda(cudaMemcpy(d_k, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d k");
    check_cuda(cudaMemcpy(d_v, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d v");
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    check_cuda(cudaDeviceSynchronize(), "t3 sync");
    verify_page_table_invariants(pool, 0, "t3_after_prefill");

    // Craft scores with NaN, -Inf, ties, and a single huge spike at block 10 (whose successor 11 has low raw score!)
    const int32_t M = cfg.max_blocks();
    std::vector<float> scores(static_cast<size_t>(cfg.n_head_kv) * M, 1.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[5] = std::numeric_limits<float>::quiet_NaN();
        row[6] = -std::numeric_limits<float>::infinity();
        row[10] = 100.0f;   // needle!
        row[11] = -5.0f;    // low raw score, MUST be boosted by 1-hop successor co-fetch to nextafter(100, -inf)!
        row[20] = 50.0f;    // tie pair
        row[21] = -2.0f;    // successor of 20
        row[25] = 50.0f;    // tied with 20
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc");

    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/10, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select1");
    verify_page_table_invariants(pool, 0, "t3_after_select1");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 admitted to sparse");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "successor block 11 co-fetched to sparse");
        expect_true(c[5] == -1 && c[6] == -1, "NaN and -Inf blocks never admitted");
    }

    // Step 2: protect block 10 & 11, admit new blocks 15 & 16 -> verify 10 & 11 stay resident (LRS protected)
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[10] = 80.0f;
        row[15] = 90.0f;
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc2");
    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/20, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select2");
    verify_page_table_invariants(pool, 0, "t3_after_select2");

    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 protected");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "block 11 protected");
        expect_true(c[15] >= cfg.sink_blocks && c[15] < cfg.local_slot_start(), "block 15 admitted");
        expect_true(c[16] >= cfg.sink_blocks && c[16] < cfg.local_slot_start(), "successor block 16 admitted");
    }

    cudaFree(d_scores);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 4: Short-context (<= resident) 100% BIT-IDENTICAL hot slab & attend() vs dense FP16 ----
void test_short_context_bit_identical() {
    std::printf("Test 4: Short-context 100%% bit-identical parity vs dense FP16 store_f16 + attend()...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16, resident = 256
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 200;
    const int32_t decode_n = 56;   // total = 256 == resident
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr, *d_out_dense = nullptr, *d_out_basin = nullptr;
    uint16_t *d_dense_k = nullptr, *d_dense_v = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t4 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t4 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t4 dq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * total_n * 4 * sizeof(float)), "t4 dscore");
    check_cuda(cudaMalloc(&d_out_dense, h_q.size() * sizeof(float)), "t4 od");
    check_cuda(cudaMalloc(&d_out_basin, h_q.size() * sizeof(float)), "t4 ob");
    check_cuda(cudaMalloc(&d_dense_k, h_k.size() * sizeof(uint16_t)), "t4 ddk");
    check_cuda(cudaMalloc(&d_dense_v, h_v.size() * sizeof(uint16_t)), "t4 ddv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d q");

    // Dense FP16 path
    store_f16(d_k, d_dense_k, kv_stride, 0, total_n, nullptr);
    store_f16(d_v, d_dense_v, kv_stride, 0, total_n, nullptr);

    // BasinKV path: prefill 200 + eager single-token decode 56
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    attend(d_q, d_dense_k, d_dense_v, total_n - 1, 1, d_score, 1, d_out_dense, D, Hq, Hk, scale, nullptr);
    attend(d_q, pool.hot_k(0), pool.hot_v(0), pool.effective_pos(total_n - 1), 1, d_score, 1, d_out_basin, D, Hq, Hk,
           scale, nullptr);
    check_cuda(cudaDeviceSynchronize(), "t4 sync");

    // Bit-for-bit hot slab & output comparison
    std::vector<uint16_t> dense_k(h_k.size()), basin_k(h_k.size()), dense_v(h_v.size()), basin_v(h_v.size());
    check_cuda(cudaMemcpy(dense_k.data(), d_dense_k, dense_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dk");
    check_cuda(cudaMemcpy(basin_k.data(), pool.hot_k(0), basin_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bk");
    check_cuda(cudaMemcpy(dense_v.data(), d_dense_v, dense_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dv");
    check_cuda(cudaMemcpy(basin_v.data(), pool.hot_v(0), basin_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bv");
    expect_true(dense_k == basin_k, "short-context hot_k is 100% bit-identical to store_f16");
    expect_true(dense_v == basin_v, "short-context hot_v is 100% bit-identical to store_f16");

    std::vector<uint32_t> od(h_q.size()), ob(h_q.size());
    check_cuda(cudaMemcpy(od.data(), d_out_dense, od.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h od");
    check_cuda(cudaMemcpy(ob.data(), d_out_basin, ob.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h ob");
    expect_true(od == ob, "short-context attend() output is 100% bit-identical to dense FP16");

    cudaFree(d_dense_v);
    cudaFree(d_dense_k);
    cudaFree(d_out_basin);
    cudaFree(d_out_dense);
    cudaFree(d_score);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 5: Long-context decode + UVA & non-UVA gather (INT8 & WHT-INT4) ----
void test_long_context_gather(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 5: Long-context gather (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);
    if (disable_uva) expect_true(!pool.is_using_uva(), "disable_uva forces staged fallback");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 512;   // 32 blocks (cold eligible = [2..27])
    const int32_t decode_n = 40;     // crosses 2+ block boundaries
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(9900 + static_cast<int>(idx_mode) * 10 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant a strong needle in cold block 8 (tokens 128..143) with known distinct V values
    for (int32_t t = 0; t < cfg.block_size; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(8 * cfg.block_size + t) * Hk + h) * D + d;
                h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                h_v[idx] = (d % 2 == 0) ? 1.25f : -0.75f;
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t5 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t5 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t5 dq");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d q");

    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    pool.submit_lookahead_f32(0, d_q);

    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }
    pool.wait_layer_ready(0);
    check_cuda(cudaDeviceSynchronize(), "t5 sync");
    verify_page_table_invariants(pool, 0, "t5_after_decode");

    // Verify block 8 & successor block 9 are resident in sparse slots AND gathered V matches planted values!
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
    check_cuda(cudaMemcpy(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t5 hv");

    const float v_max_tol  = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.55f : 0.03f;
    const float v_rmse_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.18f : 0.01f;
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s8 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 8];
        const int32_t s9 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 9];
        expect_true(s8 >= cfg.sink_blocks && s8 < cfg.local_slot_start(), "cold needle block 8 gathered to GPU");
        expect_true(s9 >= cfg.sink_blocks && s9 < cfg.local_slot_start(), "needle successor block 9 co-fetched to GPU");
        if (s8 >= 0) {
            float max_v_err = 0.0f;
            double sq_err = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
            const int64_t total_v = static_cast<int64_t>(cfg.block_size) * D;
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(s8 * cfg.block_size + t) * Hk + h) * D + d;
                    float got = __half2float(*reinterpret_cast<const half*>(&hot_v[off]));
                    float ref = (d % 2 == 0) ? 1.25f : -0.75f;
                    float diff = got - ref;
                    max_v_err = std::max(max_v_err, std::fabs(diff));
                    sq_err += static_cast<double>(diff) * diff;
                    dot += static_cast<double>(got) * ref;
                    n_got += static_cast<double>(got) * got;
                    n_ref += static_cast<double>(ref) * ref;
                }
            }
            const float rmse = static_cast<float>(std::sqrt(sq_err / static_cast<double>(total_v)));
            const float cos_sim = static_cast<float>(dot / (std::sqrt(n_got) * std::sqrt(n_ref)));
            expect_true(max_v_err < v_max_tol && rmse < v_rmse_tol && cos_sim > 0.985f,
                        "gathered needle V matches original within quant tolerance");
        }
    }

    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 6: CUDA Graph Capture & Multi-Step Replay Across Linear->Sparse & Block Boundaries ----
void test_cuda_graph_replay() {
    std::printf("Test 6: CUDA Graph capture & replay across resident + block boundaries...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    if (!graph_pool.is_using_uva()) {
        std::printf("  (UVA unavailable on this device; skipping graph capture check)\n");
        return;
    }

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 240;   // starts BEFORE resident=256!
    const int32_t steps = 64;        // runs pos=240..303: crosses 256 (linear->sparse!) + 272 + 288!

    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(steps) * Hq * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t6 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    float *d_score = nullptr, *d_out_e = nullptr, *d_out_g = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t6 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t6 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t6 dq");
    check_cuda(cudaMalloc(&d_cur_k, kv_stride * sizeof(float)), "t6 dck");
    check_cuda(cudaMalloc(&d_cur_v, kv_stride * sizeof(float)), "t6 dcv");
    check_cuda(cudaMalloc(&d_cur_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 dcq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t6 dscore");
    check_cuda(cudaMalloc(&d_out_e, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 oe");
    check_cuda(cudaMalloc(&d_out_g, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 og");
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t6 dpos");

    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d q");

    eager_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_cuda(cudaStreamSynchronize(st), "t6 prefill sync");

    // Capture ONE fixed graph for single-token BasinKV decode + attend + lookahead!
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t6 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_cur_k, d_cur_v, d_pos, st);
    attend(d_cur_q, graph_pool.hot_k(0), graph_pool.hot_v(0), 0, 1, d_score, 1, d_out_g, D, Hq, Hk, scale, st,
           0, 0, false, graph_pool.d_eff_pos(0), cfg.resident_tokens());
    graph_pool.submit_lookahead_graph_f32(0, d_cur_q, st);
    graph_pool.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t6 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t6 instantiate");
    cudaGraphDestroy(graph);

    float max_diff = 0.0f;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    for (int32_t s = 0; s < steps; ++s) {
        const long long pos = prefill_n + s;
        const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
        const size_t q_off = static_cast<size_t>(s) * Hq * D;

        // Eager step
        eager_pool.append_decode_token_f32(0, d_k + kv_off, d_v + kv_off, static_cast<int32_t>(pos), st);
        attend(d_q + q_off, eager_pool.hot_k(0), eager_pool.hot_v(0), eager_pool.effective_pos(pos), 1,
               d_score, 1, d_out_e, D, Hq, Hk, scale, st);
        eager_pool.submit_lookahead_f32(0, d_q + q_off, st);

        // Graph replay step (same graph across all 64 steps, zero re-recording!)
        check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t6 pos");
        check_cuda(cudaMemcpyAsync(d_cur_k, d_k + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 ck");
        check_cuda(cudaMemcpyAsync(d_cur_v, d_v + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cv");
        check_cuda(cudaMemcpyAsync(d_cur_q, d_q + q_off, static_cast<size_t>(Hq) * D * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cq");
        graph_pool.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, st), "t6 launch");

        check_cuda(cudaMemcpyAsync(oe.data(), d_out_e, oe.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h oe");
        check_cuda(cudaMemcpyAsync(og.data(), d_out_g, og.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h og");
        check_cuda(cudaStreamSynchronize(st), "t6 step sync");
        for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
    }
    expect_true(max_diff < 1e-4f, "CUDA graph replay matches eager decode across linear->sparse & block boundaries");

    graph_pool.sync_host_state(st);
    expect_true(graph_pool.seq_len(0) == prefill_n + steps, "graph_pool seq_len synced accurately");
    verify_page_table_invariants(graph_pool, 0, "t6_graph_final");
    verify_page_table_invariants(eager_pool, 0, "t6_eager_final");

    std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
    eager_pool.read_page_tables(0, eg2c, ec2g, st);
    graph_pool.read_page_tables(0, gg2c, gc2g, st);
    expect_true(eg2c == gg2c && ec2g == gc2g, "graph replay page tables match eager page tables exactly");

    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos);
    cudaFree(d_out_g);
    cudaFree(d_out_e);
    cudaFree(d_score);
    cudaFree(d_cur_q);
    cudaFree(d_cur_v);
    cudaFree(d_cur_k);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 7: Materialize, Truncate, Reset, and Export/Import FP16 rows ----
void test_truncate_materialize_export_import() {
    std::printf("Test 7: Materialize, truncate, reset, and export/import FP16 rows...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t total_n = 407;   // 25 full blocks + 7 open-tail rows

    std::mt19937 rng(55511);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = ud(rng);
        h_v[i] = ud(rng);
    }

    float *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t7 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t7 dv");
    check_cuda(cudaMalloc(&d_mk, h_k.size() * sizeof(uint16_t)), "t7 dmk");
    check_cuda(cudaMalloc(&d_mv, h_v.size() * sizeof(uint16_t)), "t7 dmv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d v");

    for (int32_t l = 0; l < cfg.n_layers; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, total_n);
    pool.materialize_range_f16(0, 0, total_n, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat sync");

    std::vector<uint16_t> mk(h_k.size()), mv(h_v.size());
    check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk");
    check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mv");
    float max_err = 0.0f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mv[i])) - h_v[i]));
    }
    expect_true(max_err < 0.03f, "materialize_range_f16 reconstructs flushed + open-tail rows accurately");

    // Truncate back across multiple flushed blocks to 305 (19 full + 1 open), then decode 25 more tokens
    pool.truncate_all(305);
    expect_true(pool.seq_len(0) == 305 && pool.seq_len(1) == 305, "truncate_all sets seq_len=305");
    verify_page_table_invariants(pool, 0, "t7_after_truncate");
    for (int32_t t = 305; t < 330; ++t) {
        for (int32_t l = 0; l < cfg.n_layers; ++l)
            pool.append_decode_token_f32(l, d_k + static_cast<size_t>(t) * kv_stride,
                                         d_v + static_cast<size_t>(t) * kv_stride, t);
    }
    verify_page_table_invariants(pool, 0, "t7_after_reappend");

    // Export 330 rows -> reset -> import 330 rows -> verify materialized parity!
    std::vector<uint16_t> exp_k(static_cast<size_t>(330) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(330) * kv_stride);
    pool.export_rows_f16(0, 0, 330, exp_k.data(), exp_v.data());
    pool.reset_all();
    expect_true(pool.seq_len(0) == 0, "reset_all clears seq_len");
    pool.import_rows_f16(0, exp_k.data(), exp_v.data(), 0, 330);
    expect_true(pool.seq_len(0) == 330, "import_rows_f16 restores seq_len");
    verify_page_table_invariants(pool, 0, "t7_after_import");

    pool.materialize_range_f16(0, 0, 330, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat2 sync");
    check_cuda(cudaMemcpy(mk.data(), d_mk, static_cast<size_t>(330) * kv_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk2");
    float imp_err = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(330) * kv_stride; ++i) {
        imp_err = std::max(imp_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
    }
    expect_true(imp_err < 0.05f, "export -> reset -> import preserves K values accurately");

    cudaFree(d_mv);
    cudaFree(d_mk);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 8: Regression test for #444 (cap_override = 64 > cfg.transfer_cap = 8) ----
// Qwen4 / Qwen3.5 prime sparse blocks after long-context prefill chunks via submit_lookahead_f32(..., 64)
// while BasinKvConfig::transfer_cap defaults to 8. Verify zero OOB writes, valid page tables, and exact gather
// for BOTH UVA and non-UVA paths.
void test_cap_override_exceeds_transfer_cap() {
    std::printf("Test 8: Regression #444 cap_override=64 with transfer_cap=8 (UVA & non-UVA)...\n");
    for (bool disable_uva : {false, true}) {
        BasinKvConfig cfg;
        cfg.n_layers = 2;
        cfg.n_head_q = 16;
        cfg.n_head_kv = 2;
        cfg.head_dim = 256;
        cfg.rope_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 4;
        cfg.sparse_blocks = 112;
        cfg.local_blocks = 12;   // W = 128 (2048 hot tokens, exact Qwen4 defaults)
        cfg.max_seq_len = 8192;  // 512 blocks
        cfg.transfer_cap = 8;    // default cap, strictly smaller than cap_override = 64
        cfg.successor_cofetch = false;
        cfg.index_mode = BasinIndexMode::kQuestInt8;
        cfg.host_quant = BasinHostQuant::kInt8;
        cfg.disable_uva = disable_uva;

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, Hq = cfg.n_head_q, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D;
        const int32_t seq_len = 4096;   // 256 blocks > 128 resident blocks -> > 120 eligible misses!

        std::mt19937 rng(44400 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D, 0.0f);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        // Plant strong positive signal in 64 cold blocks [10..73] (all evicted after linear backfill)
        // so topk_evict_rebind_kernel admits a full 64 misses per KV head!
        for (int32_t h = 0; h < Hq; ++h) h_q[static_cast<size_t>(h) * D + 0] = 8.0f;
        for (int32_t b = 10; b < 74; ++b) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t idx = (static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D;
                    h_k[idx + 0] = 6.0f + 0.01f * static_cast<float>(b);
                    h_v[idx + 0] = static_cast<float>(b);
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t8 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t8 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t8 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t8 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d q");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len);
            pool.submit_lookahead_f32(l, d_q, nullptr, 64);
            pool.wait_layer_ready(l, nullptr);
        }
        check_cuda(cudaDeviceSynchronize(), "t8 lookahead sync");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            verify_page_table_invariants(pool, l, disable_uva ? "t8_non_uva_prime64" : "t8_uva_prime64");
            const uint64_t admitted = pool.read_admitted_count(l);
            expect_true(admitted == static_cast<uint64_t>(Hk * 64),
                        "cap_override=64 admits full 64 blocks per KV head without corruption");

            // Verify gathered V values in hot slab match planted block IDs!
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(l, g2c, c2g);
            const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
            std::vector<uint16_t> h_hot_v(hot_elems);
            check_cuda(cudaMemcpy(h_hot_v.data(), pool.hot_v(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                       "t8 d2h hot_v");
            int bad_vals = 0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = 10; b < 74; ++b) {
                    const int32_t slot = c2g[static_cast<size_t>(h) * cfg.max_blocks() + b];
                    if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) {
                        ++bad_vals;
                        continue;
                    }
                    const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + h) * D;
                    const float got = __half2float(*reinterpret_cast<const half*>(&h_hot_v[hot_idx]));
                    if (std::fabs(got - static_cast<float>(b)) > 1.0f) ++bad_vals;
                }
            }
            expect_true(bad_vals == 0, "all 64 primed cold blocks gathered exact V data into hot slab");
        }

        // Also exercise run_select_from_scores(..., cap_override = 64) directly
        pool.score_layer_f32(0, d_q, d_scores);
        pool.run_select_from_scores(0, d_scores, cfg.sink_blocks, seq_len / cfg.block_size - cfg.local_blocks, 99, 64);
        check_cuda(cudaDeviceSynchronize(), "t8 select sync");
        verify_page_table_invariants(pool, 0, disable_uva ? "t8_non_uva_select64" : "t8_uva_select64");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("poly_basinkv_test: no GPU available (skipping)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("poly_basinkv_test: running on GPU 0 (%s, CC %d.%d)\n", prop.name, prop.major, prop.minor);

    test_quest_index_and_scoring();
    test_sphere_index_and_scoring();
    test_topk_successor_eviction();
    test_short_context_bit_identical();
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_cuda_graph_replay();
    test_truncate_materialize_export_import();
    test_cap_override_exceeds_transfer_cap();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_test: ALL PASSED\n");
    return 0;
}

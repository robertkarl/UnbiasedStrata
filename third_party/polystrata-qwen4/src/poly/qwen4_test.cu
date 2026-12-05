// src/poly/qwen4_test.cu - unit tests for Qwen4 kernels (qwen4.cu) and GDN sigmoid gate vs FP64 host references.
#include "qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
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
#include <numeric>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void test_gr_kernels(std::mt19937& rng, cudaStream_t st) {
    // Test both hc_lr=256 and hc_lr=320 to confirm no hardcoded 320 assumptions.
    for (int hc_lr : {256, 320}) {
        const int n_embd = 256, hc = 4, rows = 5;
        const float eps = 1e-6f;
        auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 1.5f);
        auto bo = rand_vec((size_t) rows * n_embd, rng, 1.0f);
        auto pinj = rand_vec((size_t) rows * hc, rng, 2.0f);
        auto wnorm = rand_vec((size_t) hc * n_embd, rng, 1.2f);
        auto lo_inj = rand_vec((size_t) rows * (hc_lr + hc), rng, 2.0f);
        auto gate = rand_vec((size_t) rows * hc * n_embd, rng, 2.0f);

        // FP64 reference for write_norm + split_silu + gate_mean
        std::vector<float> r_ref = r0, xn_ref((size_t) rows * hc * n_embd);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                double gw = 2.0 * sig64((double) pinj[t * hc + c] / hc);
                double ss = 0.0;
                for (int d = 0; d < n_embd; ++d) {
                    double v = (double) r_ref[(t * hc + c) * n_embd + d] + (double) bo[t * n_embd + d] * gw;
                    r_ref[(t * hc + c) * n_embd + d] = (float) v;
                    ss += v * v;
                }
                double inv = 1.0 / std::sqrt(ss / n_embd + eps);
                for (int d = 0; d < n_embd; ++d)
                    xn_ref[(t * hc + c) * n_embd + d] = (float) ((double) r_ref[(t * hc + c) * n_embd + d] * inv * wnorm[c * n_embd + d]);
            }
        }
        std::vector<float> lo_ref((size_t) rows * hc_lr), inj_ref((size_t) rows * hc);
        for (int t = 0; t < rows; ++t) {
            for (int k = 0; k < hc_lr; ++k) {
                double x = (double) lo_inj[t * (hc_lr + hc) + k] / hc;
                lo_ref[t * hc_lr + k] = (float) (x * sig64(x));
            }
            for (int c = 0; c < hc; ++c) inj_ref[t * hc + c] = lo_inj[t * (hc_lr + hc) + hc_lr + c];
        }
        std::vector<float> mixed_ref((size_t) rows * n_embd);
        for (int t = 0; t < rows; ++t) {
            for (int d = 0; d < n_embd; ++d) {
                double s = 0.0;
                for (int c = 0; c < hc; ++c)
                    s += (double) xn_ref[(t * hc + c) * n_embd + d] * sig64((double) gate[(t * hc + c) * n_embd + d]);
                mixed_ref[t * n_embd + d] = (float) (s / hc);
            }
        }

        float *d_r, *d_bo, *d_pinj, *d_wn, *d_xn, *d_li, *d_lo, *d_inj, *d_g, *d_mix;
        void *d_xq_fused, *d_xq_ref;
        const size_t xq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc * n_embd);
        const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);
        ck(cudaMalloc(&d_r, r0.size() * 4), "m");
        ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
        ck(cudaMalloc(&d_pinj, pinj.size() * 4), "m");
        ck(cudaMalloc(&d_wn, wnorm.size() * 4), "m");
        ck(cudaMalloc(&d_xn, xn_ref.size() * 4), "m");
        ck(cudaMalloc(&d_li, lo_inj.size() * 4), "m");
        ck(cudaMalloc(&d_lo, lo_ref.size() * 4), "m");
        ck(cudaMalloc(&d_inj, inj_ref.size() * 4), "m");
        ck(cudaMalloc(&d_g, gate.size() * 4), "m");
        ck(cudaMalloc(&d_mix, mixed_ref.size() * 4), "m");
        ck(cudaMalloc(&d_xq_fused, std::max(xq_b, mxq_b)), "m");
        ck(cudaMalloc(&d_xq_ref, std::max(xq_b, mxq_b)), "m");

        ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pinj, pinj.data(), pinj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wnorm.data(), wnorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_li, lo_inj.data(), lo_inj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_g, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "c");

        q4_gr_write_norm_quant(d_r, d_bo, d_pinj, d_wn, d_xn, d_xq_fused, n_embd, hc, rows, eps, st);
        strata::kernels::native_quantize_q8_1(d_xn, d_xq_ref, hc * n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> qf(xq_b), qr(xq_b);
        std::vector<float> r_out(r0.size()), xn_out(xn_ref.size());
        ck(cudaMemcpy(r_out.data(), d_r, r0.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(xn_out.data(), d_xn, xn_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qf.data(), d_xq_fused, xq_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qr.data(), d_xq_ref, xq_b, cudaMemcpyDeviceToHost), "c");

        if (max_diff(r_out, r_ref) > 1e-5f || max_diff(xn_out, xn_ref) > 2e-5f || qf != qr) {
            std::fprintf(stderr, "FAIL gr_write_norm_quant (hc_lr=%d): r=%.2e xn=%.2e q8_eq=%d\n",
                         hc_lr, max_diff(r_out, r_ref), max_diff(xn_out, xn_ref), (int) (qf == qr));
            std::exit(1);
        }

        q4_gr_split_silu_quant(d_li, d_lo, d_xq_fused, d_inj, hc_lr, hc, rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> lo_out(lo_ref.size()), inj_out(inj_ref.size());
        ck(cudaMemcpy(lo_out.data(), d_lo, lo_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(inj_out.data(), d_inj, inj_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        if (max_diff(lo_out, lo_ref) > 1e-5f || max_diff(inj_out, inj_ref) > 1e-6f) {
            std::fprintf(stderr, "FAIL gr_split_silu_quant (hc_lr=%d)\n", hc_lr);
            std::exit(1);
        }

        q4_gr_gate_mean_quant(d_xn, d_g, d_mix, d_xq_fused, n_embd, hc, rows, st);
        strata::kernels::native_quantize_q8_1(d_mix, d_xq_ref, n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> mix_out(mixed_ref.size());
        std::vector<uint8_t> mqf(mxq_b), mqr(mxq_b);
        ck(cudaMemcpy(mix_out.data(), d_mix, mixed_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(mqf.data(), d_xq_fused, mxq_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(mqr.data(), d_xq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
        if (max_diff(mix_out, mixed_ref) > 1e-5f || mqf != mqr) {
            std::fprintf(stderr, "FAIL gr_gate_mean_quant (hc_lr=%d): mix=%.2e q8_eq=%d\n",
                         hc_lr, max_diff(mix_out, mixed_ref), (int) (mqf == mqr));
            std::exit(1);
        }

        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_pinj); cudaFree(d_wn); cudaFree(d_xn);
        cudaFree(d_li); cudaFree(d_lo); cudaFree(d_inj); cudaFree(d_g); cudaFree(d_mix);
        cudaFree(d_xq_fused); cudaFree(d_xq_ref);
    }
    std::printf("PASS gr_kernels (hc_lr=256, 320 + Q8_1 bitwise parity)\n");
}

void test_ple_kernels(std::mt19937& rng) {
    const int n_embd = 128, hc = 4, D = n_embd * hc, conv_k = 4, dil = 3, hist_len = (conv_k - 1) * dil;
    const int rows = 11;
    const float eps = 1e-6f;
    auto pk = rand_vec((size_t) rows * D, rng, 1.0f);
    auto pv = rand_vec((size_t) rows * n_embd, rng, 1.0f);
    auto hid0 = rand_vec((size_t) rows * D, rng, 1.0f);
    auto wnk = rand_vec(D, rng, 1.0f), wnq = rand_vec(D, rng, 1.0f), wnc = rand_vec(D, rng, 1.0f);
    auto wconv = rand_vec((size_t) D * conv_k, rng, 0.5f);
    auto hist0 = rand_vec((size_t) D * hist_len, rng, 0.5f);

    // FP64 reference
    std::vector<float> gated_ref((size_t) rows * D), cin_ref((size_t) rows * D);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            double ssk = 0, ssq = 0;
            for (int d = 0; d < n_embd; ++d) {
                double kv = pk[(t * hc + c) * n_embd + d], qv = hid0[(t * hc + c) * n_embd + d];
                ssk += kv * kv; ssq += qv * qv;
            }
            double ik = 1.0 / std::sqrt(ssk / n_embd + eps), iq = 1.0 / std::sqrt(ssq / n_embd + eps);
            double dot = 0;
            for (int d = 0; d < n_embd; ++d) {
                double k = pk[(t * hc + c) * n_embd + d] * ik * wnk[c * n_embd + d];
                double q = hid0[(t * hc + c) * n_embd + d] * iq * wnq[c * n_embd + d];
                dot += k * q;
            }
            double s = dot / std::sqrt((double) n_embd);
            double sgn = s > 0.0 ? 1.0 : (s < 0.0 ? -1.0 : 0.0);
            double g = sig64(sgn * std::sqrt(std::max(std::fabs(s), 1e-6)));
            double ssg = 0;
            for (int d = 0; d < n_embd; ++d) {
                double gv = (double) pv[t * n_embd + d] * g;
                gated_ref[(t * hc + c) * n_embd + d] = (float) gv;
                ssg += gv * gv;
            }
            double ig = 1.0 / std::sqrt(ssg / n_embd + eps);
            for (int d = 0; d < n_embd; ++d)
                cin_ref[(t * hc + c) * n_embd + d] = (float) ((double) gated_ref[(t * hc + c) * n_embd + d] * ig * wnc[c * n_embd + d]);
        }
    }
    std::vector<float> hid_ref = hid0, hist_ref = hist0;
    for (int c = 0; c < D; ++c) {
        std::vector<double> ring(hist_len);
        for (int h = 0; h < hist_len; ++h) ring[h] = hist_ref[c * hist_len + h];
        for (int t = 0; t < rows; ++t) {
            double x_cur = cin_ref[t * D + c];
            double acc = wconv[c * conv_k + (conv_k - 1)] * x_cur;
            for (int k = 0; k < conv_k - 1; ++k) acc += wconv[c * conv_k + k] * ring[k * dil];
            double co = acc * sig64(acc);
            hid_ref[t * D + c] = (float) ((double) hid_ref[t * D + c] + (double) gated_ref[t * D + c] + co);
            for (int h = 0; h < hist_len - 1; ++h) ring[h] = ring[h + 1];
            ring[hist_len - 1] = x_cur;
        }
        for (int h = 0; h < hist_len; ++h) hist_ref[c * hist_len + h] = (float) ring[h];
    }

    float *d_pk, *d_pv, *d_hid, *d_wnk, *d_wnq, *d_wnc, *d_g, *d_cin, *d_wc, *d_hist;
    ck(cudaMalloc(&d_pk, pk.size() * 4), "m"); ck(cudaMalloc(&d_pv, pv.size() * 4), "m");
    ck(cudaMalloc(&d_hid, hid0.size() * 4), "m"); ck(cudaMalloc(&d_wnk, wnk.size() * 4), "m");
    ck(cudaMalloc(&d_wnq, wnq.size() * 4), "m"); ck(cudaMalloc(&d_wnc, wnc.size() * 4), "m");
    ck(cudaMalloc(&d_g, gated_ref.size() * 4), "m"); ck(cudaMalloc(&d_cin, cin_ref.size() * 4), "m");
    ck(cudaMalloc(&d_wc, wconv.size() * 4), "m"); ck(cudaMalloc(&d_hist, hist0.size() * 4), "m");
    ck(cudaMemcpy(d_pk, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_pv, pv.data(), pv.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_hid, hid0.data(), hid0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnk, wnk.data(), wnk.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnq, wnq.data(), wnq.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnc, wnc.data(), wnc.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wc, wconv.data(), wconv.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_hist, hist0.data(), hist0.size() * 4, cudaMemcpyHostToDevice), "c");

    q4_ple_gate_norm(d_pk, d_pv, d_hid, d_wnk, d_wnq, d_wnc, d_g, d_cin, n_embd, hc, rows, eps, nullptr);
    q4_ple_conv_res(d_cin, d_g, d_wc, d_hist, d_hid, D, conv_k, dil, rows, nullptr);
    std::vector<float> hid_out(hid0.size()), hist_out(hist0.size());
    ck(cudaMemcpy(hid_out.data(), d_hid, hid0.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(hist_out.data(), d_hist, hist0.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(hid_out, hid_ref) > 2e-5f || max_diff(hist_out, hist_ref) > 2e-5f) {
        std::fprintf(stderr, "FAIL ple_kernels: hid=%.2e hist=%.2e\n", max_diff(hid_out, hid_ref), max_diff(hist_out, hist_ref));
        std::exit(1);
    }
    cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_hid); cudaFree(d_wnk); cudaFree(d_wnq);
    cudaFree(d_wnc); cudaFree(d_g); cudaFree(d_cin); cudaFree(d_wc); cudaFree(d_hist);
    std::printf("PASS ple_kernels (gate_norm + dilated conv1d dil=3, hist=9)\n");
}

void test_qsa_kernels(std::mt19937& rng) {
    // Test QSA pool (with >16 rows to stress race-free path), score, top-k, and sparse GQA decode + batch vs FP64!
    const int idx_dim = 128, idx_heads = 4, idx_block = 4, top_blocks = 16;
    const int n_kv_total = 131; // 32 complete blocks + 3 tail cells -> top_blocks=16 < 32 triggers sparse!
    const int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64, sections = 32;
    const float theta_scale = std::pow(10000000.0f, -2.0f / n_rot);
    const float scale = 1.0f / std::sqrt((float) head_dim);
    const float eps = 1e-6f;
    const int sel_cap = top_blocks * idx_block + idx_block - 1;

    auto kraw_all = rand_vec((size_t) n_kv_total * idx_dim, rng, 1.0f);
    auto wkn = rand_vec(idx_dim, rng, 1.0f);
    auto idx_q = rand_vec((size_t) 2 * idx_heads * idx_dim, rng, 1.0f);
    auto q_attn = rand_vec((size_t) 2 * n_head * head_dim, rng, 0.5f);
    auto k_f32 = rand_vec((size_t) n_kv_total * n_kv * head_dim, rng, 0.5f);
    auto v_f32 = rand_vec((size_t) n_kv_total * n_kv * head_dim, rng, 0.5f);
    std::vector<uint16_t> k_f16(k_f32.size()), v_f16(v_f32.size());
    for (size_t i = 0; i < k_f32.size(); ++i) {
        __half kh = __float2half(k_f32[i]), vh = __float2half(v_f32[i]);
        std::memcpy(&k_f16[i], &kh, 2); std::memcpy(&v_f16[i], &vh, 2);
        k_f32[i] = __half2float(kh); v_f32[i] = __half2float(vh);
    }

    // Feed kraw in two chunks (101 rows > 16, then 30 rows) to verify cross-batch ring continuity and race-freedom!
    float *d_kraw, *d_wkn, *d_ring, *d_pool, *d_iq, *d_sc, *d_q, *d_out, *d_part;
    uint16_t *d_kf16, *d_vf16;
    int32_t *d_sel, *d_cnt;
    const int max_b = n_kv_total / idx_block;
    const size_t part_floats = 16ull * n_head * 8 * (head_dim + 2);
    ck(cudaMalloc(&d_kraw, kraw_all.size() * 4), "m");
    ck(cudaMalloc(&d_wkn, idx_dim * 4), "m");
    ck(cudaMalloc(&d_ring, 32 * idx_dim * 4), "m");
    ck(cudaMalloc(&d_pool, max_b * idx_dim * 4), "m");
    ck(cudaMalloc(&d_iq, idx_q.size() * 4), "m");
    ck(cudaMalloc(&d_sc, 2 * max_b * 4), "m");
    ck(cudaMalloc(&d_sel, 2 * sel_cap * 4), "m");
    ck(cudaMalloc(&d_cnt, 2 * 4), "m");
    ck(cudaMalloc(&d_q, q_attn.size() * 4), "m");
    ck(cudaMalloc(&d_kf16, k_f16.size() * 2), "m");
    ck(cudaMalloc(&d_vf16, v_f16.size() * 2), "m");
    ck(cudaMalloc(&d_out, q_attn.size() * 4), "m");
    ck(cudaMalloc(&d_part, part_floats * 4), "m");
    ck(cudaMemset(d_ring, 0, 32 * idx_dim * 4), "z");
    ck(cudaMemcpy(d_kraw, kraw_all.data(), kraw_all.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wkn, wkn.data(), idx_dim * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_iq, idx_q.data(), idx_q.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_q, q_attn.data(), q_attn.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_kf16, k_f16.data(), k_f16.size() * 2, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_vf16, v_f16.data(), v_f16.size() * 2, cudaMemcpyHostToDevice), "c");

    // Feed kraw in three chunks: 101 rows (>28 large path), 20 rows (<=28 small path), 10 rows (<=28 small path)
    q4_idx_store_pool(d_kraw, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 101, eps, nullptr);
    q4_idx_store_pool(d_kraw + 101 * idx_dim, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 101, 101, 20, eps, nullptr);
    q4_idx_store_pool(d_kraw + 121 * idx_dim, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 121, 121, 10, eps, nullptr);
    q4_qsa_score(d_iq, d_pool, d_sc, max_b, max_b, idx_heads, idx_dim, idx_block, n_kv_total - 2, 2, nullptr);
    q4_qsa_topk(d_sc, max_b, d_sel, sel_cap, d_cnt, top_blocks, idx_block, n_kv_total - 2, 2, nullptr);
    q4_qsa_attend(d_q, d_kf16, d_vf16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out, d_part, part_floats,
                  head_dim, n_head, n_kv, 2, scale, 0, nullptr);

    std::vector<float> pool_out(max_b * idx_dim), out_gpu(q_attn.size());
    std::vector<int32_t> sel_out(2 * sel_cap), cnt_out(2);
    ck(cudaMemcpy(pool_out.data(), d_pool, pool_out.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sel_out.data(), d_sel, sel_out.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(cnt_out.data(), d_cnt, 8, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * 4, cudaMemcpyDeviceToHost), "c");

    // FP64 reference for pool + score + topk + sparse GQA
    std::vector<float> pool_ref(max_b * idx_dim);
    for (int b = 0; b < max_b; ++b) {
        std::vector<double> m(idx_dim, 0.0);
        for (int k = 0; k < idx_block; ++k)
            for (int d = 0; d < idx_dim; ++d) m[d] += kraw_all[(b * idx_block + k) * idx_dim + d];
        double ss = 0.0;
        for (int d = 0; d < idx_dim; ++d) { m[d] /= idx_block; ss += m[d] * m[d]; }
        double inv = 1.0 / std::sqrt(ss / idx_dim + eps);
        for (int d = 0; d < idx_dim; ++d) m[d] = m[d] * inv * wkn[d];
        for (int d = 0; d < n_rot / 2; ++d) {
            double th = (double) (b * idx_block) * std::pow((double) theta_scale, (double) d);
            double c = std::cos(th), s = std::sin(th);
            double x0 = m[d], x1 = m[d + n_rot / 2];
            pool_ref[b * idx_dim + d] = (float) (x0 * c - x1 * s);
            pool_ref[b * idx_dim + d + n_rot / 2] = (float) (x0 * s + x1 * c);
        }
        for (int d = n_rot; d < idx_dim; ++d) pool_ref[b * idx_dim + d] = (float) m[d];
    }
    if (max_diff(pool_out, pool_ref) > 2e-5f) {
        std::fprintf(stderr, "FAIL qsa_pool: diff=%.2e\n", max_diff(pool_out, pool_ref));
        std::exit(1);
    }

    std::vector<float> out_ref(q_attn.size(), 0.f);
    for (int qi = 0; qi < 2; ++qi) {
        const int p = n_kv_total - 2 + qi;
        const int nv = (p + 1) / idx_block;
        const int n_tail = (p + 1) - nv * idx_block;
        std::vector<std::pair<double, int>> bs;
        for (int b = 0; b < nv; ++b) {
            double tot = 0.0;
            for (int h = 0; h < idx_heads; ++h) {
                double d = 0.0;
                for (int i = 0; i < idx_dim; ++i)
                    d += (double) idx_q[(qi * idx_heads + h) * idx_dim + i] * pool_ref[b * idx_dim + i];
                if (d > 0.0) tot += d;
            }
            bs.push_back({tot / std::sqrt((double) idx_dim), b});
        }
        std::stable_sort(bs.begin(), bs.end(), [](auto& a, auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int> picked;
        for (int i = 0; i < top_blocks; ++i) picked.push_back(bs[i].second);
        std::sort(picked.begin(), picked.end());
        std::vector<int> cells;
        for (int b : picked) for (int c = 0; c < idx_block; ++c) cells.push_back(b * idx_block + c);
        for (int t = 0; t < n_tail; ++t) cells.push_back(nv * idx_block + t);
        if (cnt_out[qi] != (int) cells.size()) {
            std::fprintf(stderr, "FAIL qsa_topk count: got %d want %zu\n", cnt_out[qi], cells.size());
            std::exit(1);
        }
        for (size_t j = 0; j < cells.size(); ++j) {
            if (sel_out[qi * sel_cap + j] != cells[j]) {
                std::fprintf(stderr, "FAIL qsa_topk cell %zu: got %d want %d\n", j, sel_out[qi * sel_cap + j], cells[j]);
                std::exit(1);
            }
        }
        const int G = n_head / n_kv;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            double mx = -1e30;
            std::vector<double> logits(cells.size());
            for (size_t j = 0; j < cells.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d)
                    dot += (double) q_attn[(qi * n_head + h) * head_dim + d] *
                           k_f32[(cells[j] * n_kv + kvh) * head_dim + d];
                logits[j] = dot * scale;
                mx = std::max(mx, logits[j]);
            }
            double l = 0.0;
            for (double& x : logits) { x = std::exp(x - mx); l += x; }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < cells.size(); ++j)
                    acc += logits[j] * v_f32[(cells[j] * n_kv + kvh) * head_dim + d];
                out_ref[(qi * n_head + h) * head_dim + d] = (float) (acc / l);
            }
        }
    }
    if (max_diff(out_gpu, out_ref) > 5e-5f) {
        std::fprintf(stderr, "FAIL qsa_attend_split: diff=%.2e\n", max_diff(out_gpu, out_ref));
        std::exit(1);
    }
    // Also verify batch kernel (part_buf=nullptr) matches split kernel!
    q4_qsa_attend(d_q, d_kf16, d_vf16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out, nullptr, 0,
                  head_dim, n_head, n_kv, 2, scale, 0, nullptr);
    ck(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(out_gpu, out_ref) > 5e-5f) {
        std::fprintf(stderr, "FAIL qsa_attend_batch: diff=%.2e\n", max_diff(out_gpu, out_ref));
        std::exit(1);
    }

    cudaFree(d_kraw); cudaFree(d_wkn); cudaFree(d_ring); cudaFree(d_pool); cudaFree(d_iq);
    cudaFree(d_sc); cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_q); cudaFree(d_kf16);
    cudaFree(d_vf16); cudaFree(d_out); cudaFree(d_part);
    std::printf("PASS qsa_kernels (cross-batch pool>16, score, radix top-k, split+batch sparse GQA)\n");
}

void test_gdn_sigmoid(std::mt19937& rng) {
    // Verify gdn_step_sigmoid uses sigmoid(z) rather than silu(z) by comparing against gdn_step * 1/z!
    const int dim = 128, n_head = 4, k_heads = 2, rows = 3;
    const size_t row_n = (size_t) (2 * k_heads + n_head) * dim;
    auto qkv0 = rand_vec(rows * row_n, rng, 0.5f);
    auto alpha0 = rand_vec(rows * n_head, rng, 0.5f);
    auto beta0 = rand_vec(rows * n_head, rng, 0.5f);
    auto dt = rand_vec(n_head, rng, 0.2f);
    auto a = rand_vec(n_head, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto z = rand_vec(rows * n_head * dim, rng, 1.5f);
    for (float& x : z) if (std::fabs(x) < 0.25f) x = 0.5f;
    auto onorm = rand_vec(dim, rng, 1.0f);

    float *dq, *da, *db, *ddt, *da_p, *ds, *dz, *dn, *do1, *do2;
    ck(cudaMalloc(&dq, qkv0.size() * 4), "m"); ck(cudaMalloc(&da, alpha0.size() * 4), "m");
    ck(cudaMalloc(&db, beta0.size() * 4), "m"); ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m"); ck(cudaMalloc(&ds, n_head * dim * dim * 4), "m");
    ck(cudaMalloc(&dz, z.size() * 4), "m"); ck(cudaMalloc(&dn, onorm.size() * 4), "m");
    ck(cudaMalloc(&do1, z.size() * 4), "m"); ck(cudaMalloc(&do2, z.size() * 4), "m");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dn, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");

    // Run silu (stock gdn_step)
    ck(cudaMemcpy(dq, qkv0.data(), qkv0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da, alpha0.data(), alpha0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(db, beta0.data(), beta0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(ds, 0, n_head * dim * dim * 4), "z");
    gdn_step(dq, da, db, ddt, da_p, ds, dz, dn, do1, dim, n_head, k_heads, rows, 1e-6f, nullptr);

    // Run sigmoid (gdn_step_sigmoid)
    ck(cudaMemcpy(dq, qkv0.data(), qkv0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da, alpha0.data(), alpha0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(db, beta0.data(), beta0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(ds, 0, n_head * dim * dim * 4), "z");
    gdn_step_sigmoid(dq, da, db, ddt, da_p, ds, dz, dn, do2, dim, n_head, k_heads, rows, 1e-6f, nullptr);

    std::vector<float> o_silu(z.size()), o_sig(z.size());
    ck(cudaMemcpy(o_silu.data(), do1, z.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_sig.data(), do2, z.size() * 4, cudaMemcpyDeviceToHost), "c");
    float md = 0.f;
    for (size_t i = 0; i < z.size(); ++i) md = std::max(md, std::fabs(o_sig[i] * z[i] - o_silu[i]));
    if (md > 1e-5f) {
        std::fprintf(stderr, "FAIL gdn_step_sigmoid: diff=%.2e\n", md);
        std::exit(1);
    }
    cudaFree(dq); cudaFree(da); cudaFree(db); cudaFree(ddt); cudaFree(da_p);
    cudaFree(ds); cudaFree(dz); cudaFree(dn); cudaFree(do1); cudaFree(do2);
    std::printf("PASS gdn_step_sigmoid (exact sigmoid(z) vs silu(z)/z)\n");
}

void test_gdn_decode_fused(std::mt19937& rng, cudaStream_t st) {
    // Verify q4_gdn_decode_fused matches unfused q4_split_2d + conv4_silu + gdn_step_sigmoid + Q8_1 quant
    // across outputs, updated conv history, updated recurrent state, window snapshots, and Q8_1 bytes.
    const int s_dim = 128, v_heads = 4, k_heads = 2, rows = 4;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    const size_t past_n = (size_t) conv_dim * 3;
    const size_t state_n = (size_t) v_heads * s_dim * s_dim;
    const size_t rec_stride = past_n + state_n;
    const unsigned snaps = (1u << 0) | (1u << 2);   // 2 snapshots: after row 0 and row 2
    const float eps = 1e-6f;

    auto qg0 = rand_vec((size_t) rows * qg_stride, rng, 0.5f);
    auto ba0 = rand_vec((size_t) rows * 2 * v_heads, rng, 0.5f);
    auto conv_w = rand_vec((size_t) conv_dim * 4, rng, 0.4f);
    auto past0 = rand_vec(past_n, rng, 0.3f);
    auto state0 = rand_vec(state_n, rng, 0.2f);
    auto dt = rand_vec(v_heads, rng, 0.2f);
    auto a = rand_vec(v_heads, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto onorm = rand_vec(s_dim, rng, 1.0f);

    const size_t q8_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(d_inner);
    float *dqg, *dba, *dcw, *ddt, *da_p, *don;
    float *dp_ref, *ds_ref, *dproj, *dz, *dqkv_ref, *da_ref, *db_ref, *do_ref, *dsnap_ref;
    float *dp_fus, *ds_fus, *dqkv_fus, *da_fus, *db_fus, *do_fus, *dsnap_fus;
    uint8_t *dq8_ref, *dq8_fus;
    ck(cudaMalloc(&dqg, qg0.size() * 4), "m"); ck(cudaMalloc(&dba, ba0.size() * 4), "m");
    ck(cudaMalloc(&dcw, conv_w.size() * 4), "m"); ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m"); ck(cudaMalloc(&don, onorm.size() * 4), "m");
    ck(cudaMalloc(&dp_ref, past_n * 4), "m"); ck(cudaMalloc(&ds_ref, state_n * 4), "m");
    ck(cudaMalloc(&dproj, (size_t) rows * conv_dim * 4), "m"); ck(cudaMalloc(&dz, (size_t) rows * d_inner * 4), "m");
    ck(cudaMalloc(&dqkv_ref, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&da_ref, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&db_ref, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&do_ref, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_ref, 2 * rec_stride * 4), "m");
    ck(cudaMalloc(&dp_fus, past_n * 4), "m"); ck(cudaMalloc(&ds_fus, state_n * 4), "m");
    ck(cudaMalloc(&dqkv_fus, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&da_fus, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&db_fus, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&do_fus, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_fus, 2 * rec_stride * 4), "m");
    ck(cudaMalloc(&dq8_ref, q8_bytes), "m"); ck(cudaMalloc(&dq8_fus, q8_bytes), "m");

    ck(cudaMemcpy(dqg, qg0.data(), qg0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dba, ba0.data(), ba0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dcw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(don, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dp_ref, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ds_ref, state0.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dp_fus, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ds_fus, state0.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(dsnap_ref, 0, 2 * rec_stride * 4), "z");
    ck(cudaMemset(dsnap_fus, 0, 2 * rec_stride * 4), "z");

    // Unfused reference
    q4_split_2d(dqg, dproj, dz, conv_dim, d_inner, rows, st);
    q4_split_2d(dba, db_ref, da_ref, v_heads, v_heads, rows, st);
    conv4_silu(dproj, dp_ref, dcw, dqkv_ref, conv_dim, rows, st, dsnap_ref, rec_stride, snaps);
    gdn_step_sigmoid(dqkv_ref, da_ref, db_ref, ddt, da_p, ds_ref, dz, don, do_ref,
                     s_dim, v_heads, k_heads, rows, eps, st, dsnap_ref + past_n, rec_stride, snaps);
    strata::kernels::native_quantize_q8_1(do_ref, dq8_ref, d_inner, rows, st);

    // Fused decode path
    q4_gdn_decode_fused(dqg, dba, dcw, dp_fus, dqkv_fus, da_fus, db_fus, ddt, da_p, ds_fus, don,
                        do_fus, dq8_fus, s_dim, v_heads, k_heads, rows, eps, st,
                        dsnap_fus, dsnap_fus + past_n, rec_stride, snaps);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> o_ref((size_t) rows * d_inner), o_fus((size_t) rows * d_inner);
    std::vector<float> p_ref(past_n), p_fus(past_n), s_ref(state_n), s_fus(state_n);
    std::vector<float> sn_ref(2 * rec_stride), sn_fus(2 * rec_stride);
    std::vector<uint8_t> q8_ref(q8_bytes), q8_fus(q8_bytes);
    ck(cudaMemcpy(o_ref.data(), do_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_fus.data(), do_fus, o_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(p_ref.data(), dp_ref, past_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(p_fus.data(), dp_fus, past_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_ref.data(), ds_ref, state_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_fus.data(), ds_fus, state_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sn_ref.data(), dsnap_ref, sn_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sn_fus.data(), dsnap_fus, sn_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(q8_ref.data(), dq8_ref, q8_bytes, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(q8_fus.data(), dq8_fus, q8_bytes, cudaMemcpyDeviceToHost), "c");

    if (max_diff(o_ref, o_fus) > 1e-5f || max_diff(p_ref, p_fus) > 0.f ||
        max_diff(s_ref, s_fus) > 1e-5f || max_diff(sn_ref, sn_fus) > 1e-5f) {
        std::fprintf(stderr, "FAIL gdn_decode_fused: out=%.2e past=%.2e state=%.2e snap=%.2e\n",
                     max_diff(o_ref, o_fus), max_diff(p_ref, p_fus), max_diff(s_ref, s_fus), max_diff(sn_ref, sn_fus));
        std::exit(1);
    }
    if (q8_ref != q8_fus) {
        // Allow at most +/-1 LSB code drift if float rounding differed by 1 ULP; verify closely.
        std::vector<uint8_t> q8_ref_from_fus(q8_bytes);
        strata::kernels::native_quantize_q8_1(do_fus, dq8_ref, d_inner, rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(q8_ref_from_fus.data(), dq8_ref, q8_bytes, cudaMemcpyDeviceToHost), "c");
        if (q8_ref_from_fus != q8_fus) {
            std::fprintf(stderr, "FAIL gdn_decode_fused: fused Q8_1 bytes != native_quantize_q8_1(out)\n");
            std::exit(1);
        }
    }

    cudaFree(dqg); cudaFree(dba); cudaFree(dcw); cudaFree(ddt); cudaFree(da_p); cudaFree(don);
    cudaFree(dp_ref); cudaFree(ds_ref); cudaFree(dproj); cudaFree(dz); cudaFree(dqkv_ref);
    cudaFree(da_ref); cudaFree(db_ref); cudaFree(do_ref); cudaFree(dsnap_ref);
    cudaFree(dp_fus); cudaFree(ds_fus); cudaFree(dqkv_fus); cudaFree(da_fus);
    cudaFree(db_fus); cudaFree(do_fus); cudaFree(dsnap_fus); cudaFree(dq8_ref); cudaFree(dq8_fus);
    std::printf("PASS gdn_decode_fused (conv+L2+gates+state+sigmoid+Q8_1+snaps parity)\n");
}

#if !defined(STRATA_GPU_METAL)
void test_gr_fused_gemv_and_swiglu(std::mt19937& rng, cudaStream_t st) {
    // 1. SwiGLU clamp + Q8_1 fusion (shared expert & routed experts)
    {
        const int n = 512, rows = 8;
        const float limit = 7.0f;
        auto g = rand_vec((size_t) rows * n, rng, 3.0f);
        auto u = rand_vec((size_t) rows * n, rng, 3.0f);
        std::vector<float> gu((size_t) rows * 2 * n);
        for (int r = 0; r < rows; ++r) {
            std::copy_n(g.data() + r * n, n, gu.data() + r * 2 * n);
            std::copy_n(u.data() + r * n, n, gu.data() + r * 2 * n + n);
        }
        const size_t qb = (size_t) rows * strata::kernels::native_q8_1_bytes(n);
        float *dg, *du, *dgu, *dh;
        void *dq_ref, *dq_sh, *dq_ro;
        ck(cudaMalloc(&dg, g.size() * 4), "m"); ck(cudaMalloc(&du, u.size() * 4), "m");
        ck(cudaMalloc(&dgu, gu.size() * 4), "m"); ck(cudaMalloc(&dh, g.size() * 4), "m");
        ck(cudaMalloc(&dq_ref, qb), "m"); ck(cudaMalloc(&dq_sh, qb), "m"); ck(cudaMalloc(&dq_ro, qb), "m");
        ck(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dgu, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice), "c");
        swiglu_clamp(dg, du, dh, rows * n, limit, st);
        strata::kernels::native_quantize_q8_1(dh, dq_ref, rows * n, 1, st);
        q4_swiglu_clamp_q8_1(dg, du, dq_sh, n, rows, limit, st);
        swiglu_clamp_q8_rows(dgu, dq_ro, n, rows, limit, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> r0(qb), r1(qb), r2(qb);
        ck(cudaMemcpy(r0.data(), dq_ref, qb, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(r1.data(), dq_sh, qb, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(r2.data(), dq_ro, qb, cudaMemcpyDeviceToHost), "c");
        if (r0 != r1 || r0 != r2) {
            std::fprintf(stderr, "FAIL swiglu_clamp_q8: sh_eq=%d ro_eq=%d\n", (int)(r0 == r1), (int)(r0 == r2));
            std::exit(1);
        }
        cudaFree(dg); cudaFree(du); cudaFree(dgu); cudaFree(dh);
        cudaFree(dq_ref); cudaFree(dq_sh); cudaFree(dq_ro);
    }

    // Synthetic quantized weight builders (valid Q8_0, Q6_K, BF16 blocks)
    auto make_q8_0 = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 32);
        std::vector<uint8_t> buf(nb * 34);
        std::uniform_int_distribution<int> qd(-120, 120);
        std::uniform_real_distribution<float> sd(0.01f, 0.05f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 34;
            __half h = __float2half(sd(rng));
            std::memcpy(p, &h, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) qd(rng);
        }
        return buf;
    };
    auto make_q6_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 210);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_int_distribution<int> scd(-20, 20);
        std::uniform_real_distribution<float> sd(0.005f, 0.02f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 210;
            for (int i = 0; i < 192; ++i) p[i] = (uint8_t) bd(rng);
            for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) scd(rng);
            __half h = __float2half(sd(rng));
            std::memcpy(p + 208, &h, 2);
        }
        return buf;
    };
    auto make_bf16 = [&](int n_in, int n_out) {
        auto f = rand_vec((size_t) n_in * (size_t) n_out, rng, 0.25f);
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            out[i] = (uint16_t) (u >> 16);
        }
        return out;
    };

    // 2. Fused GR down(+inject) + SiLU + Q8_1 & Fused GR up + gate_mean + Q8_1 across hc_lr=256/320 & rows=1,3,8
    const int n_embd = 256, hc = 4, hc_dim = hc * n_embd;
    unsigned* d_cnt = nullptr;
    ck(cudaMalloc(&d_cnt, 64 * sizeof(unsigned)), "m");
    ck(cudaMemset(d_cnt, 0, 64 * sizeof(unsigned)), "z");

    for (int hc_lr : {256, 320}) {
        for (int rows : {1, 3, 8}) {
            auto xn = rand_vec((size_t) rows * hc_dim, rng, 0.8f);
            float *d_xn, *d_li, *d_lo_ref, *d_lo_fus, *d_inj_ref, *d_inj_fus;
            float *d_gate, *d_mix_ref, *d_mix_fus;
            void *d_xnq, *d_loq_ref, *d_loq_fus, *d_mixq_ref, *d_mixq_fus;
            const size_t xnq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
            const size_t loq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr);
            const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);

            ck(cudaMalloc(&d_xn, xn.size() * 4), "m");
            ck(cudaMalloc(&d_li, (size_t) rows * (hc_lr + hc) * 4), "m");
            ck(cudaMalloc(&d_lo_ref, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_lo_fus, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_inj_ref, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_inj_fus, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_gate, (size_t) rows * hc_dim * 4), "m");
            ck(cudaMalloc(&d_mix_ref, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_mix_fus, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_xnq, xnq_b), "m");
            ck(cudaMalloc(&d_loq_ref, loq_b), "m");
            ck(cudaMalloc(&d_loq_fus, loq_b), "m");
            ck(cudaMalloc(&d_mixq_ref, mxq_b), "m");
            ck(cudaMalloc(&d_mixq_fus, mxq_b), "m");
            ck(cudaMemcpy(d_xn, xn.data(), xn.size() * 4, cudaMemcpyHostToDevice), "c");
            strata::kernels::native_quantize_q8_1(d_xn, d_xnq, hc_dim, rows, st);

            // Test down_inject: Q8_0 (8), Q6_K (14), BF16 (30)
            for (int wt : {8, 14, 30}) {
                const int n_out = hc_lr + hc;
                void* dw = nullptr;
                if (wt == 8) {
                    auto b = make_q8_0(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 14) {
                    auto b = make_q6_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else {
                    auto b = make_bf16(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size() * 2), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_xn, d_li, hc_dim, n_out, n_out, rows, st);
                }
                q4_gr_split_silu_quant(d_li, d_lo_ref, d_loq_ref, d_inj_ref, hc_lr, hc, rows, st);

                const bool ok = q4_gr_down_silu_quant(wt, dw, d_xnq, d_xn, d_lo_fus, d_loq_fus, d_inj_fus, d_cnt,
                                                      hc_dim, hc_lr, hc, true, rows, st);
                if (!ok) {
                    std::fprintf(stderr, "FAIL q4_gr_down_silu_quant returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> lr((size_t) rows * hc_lr), lf((size_t) rows * hc_lr);
                std::vector<float> ir((size_t) rows * hc), ifu((size_t) rows * hc);
                std::vector<uint8_t> qr(loq_b), qf(loq_b);
                ck(cudaMemcpy(lr.data(), d_lo_ref, lr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(lf.data(), d_lo_fus, lf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ir.data(), d_inj_ref, ir.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ifu.data(), d_inj_fus, ifu.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qr.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_loq_fus, loq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(lr, lf) > 2e-5f || max_diff(ir, ifu) > 2e-5f) {
                    std::fprintf(stderr, "FAIL gr_down (wt=%d hc_lr=%d rows=%d): lo=%.2e inj=%.2e\n",
                                 wt, hc_lr, rows, max_diff(lr, lf), max_diff(ir, ifu));
                    std::exit(1);
                }
                // Check fused Q8_1 matches native_quantize_q8_1(d_lo_fus) bitwise!
                strata::kernels::native_quantize_q8_1(d_lo_fus, d_loq_ref, hc_lr, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qr.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                if (qr != qf) {
                    std::fprintf(stderr, "FAIL gr_down Q8_1 mismatch (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            // Test up + gate_mean + Q8_1: Q6_K (14, hc_lr=256 only), Q8_0 (8), BF16 (30)
            for (int wt : {14, 8, 30}) {
                if (wt == 14 && (hc_lr % 256) != 0) continue;
                void* dw = nullptr;
                if (wt == 14) {
                    auto b = make_q6_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_loq_fus, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 8) {
                    auto b = make_q8_0(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_loq_fus, d_gate, hc_lr, hc_dim, rows, st);
                } else {
                    auto b = make_bf16(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size() * 2), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_lo_fus, d_gate, hc_lr, hc_dim, hc_dim, rows, st);
                }
                q4_gr_gate_mean_quant(d_xn, d_gate, d_mix_ref, d_mixq_ref, n_embd, hc, rows, st);
                const bool ok = q4_gr_up_gate_mean_quant(wt, dw, d_loq_fus, d_lo_fus, d_xn, d_mix_fus, d_mixq_fus, d_cnt,
                                                         n_embd, hc, hc_lr, rows, st);
                if (!ok) {
                    std::fprintf(stderr, "FAIL q4_gr_up_gate_mean_quant returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> mr((size_t) rows * n_embd), mf((size_t) rows * n_embd);
                std::vector<uint8_t> qr(mxq_b), qf(mxq_b);
                ck(cudaMemcpy(mr.data(), d_mix_ref, mr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(mf.data(), d_mix_fus, mf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_mixq_fus, mxq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(mr, mf) > 2e-5f) {
                    std::fprintf(stderr, "FAIL gr_up (wt=%d hc_lr=%d rows=%d): mix=%.2e\n", wt, hc_lr, rows, max_diff(mr, mf));
                    std::exit(1);
                }
                strata::kernels::native_quantize_q8_1(d_mix_fus, d_mixq_ref, n_embd, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qr.data(), d_mixq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
                if (qr != qf) {
                    std::fprintf(stderr, "FAIL gr_up Q8_1 mismatch (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            cudaFree(d_xn); cudaFree(d_li); cudaFree(d_lo_ref); cudaFree(d_lo_fus);
            cudaFree(d_inj_ref); cudaFree(d_inj_fus); cudaFree(d_gate);
            cudaFree(d_mix_ref); cudaFree(d_mix_fus); cudaFree(d_xnq);
            cudaFree(d_loq_ref); cudaFree(d_loq_fus); cudaFree(d_mixq_ref); cudaFree(d_mixq_fus);
        }
    }
    cudaFree(d_cnt);
    std::printf("PASS gr_fused_gemv_and_swiglu (Q8_0/Q6_K/BF16, hc_lr=256/320, rows=1/3/8 + bitwise Q8_1)\n");
}

void test_moe_combine_gr_write(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, hc = 4, n_used = 8, n_exp = 32, n_taps = 5;
    for (int rows : {1, 3, 8}) {
        for (bool use_scale : {false, true}) {
            for (bool use_tap : {false, true}) {
                const auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 0.5f);
                const auto fo0 = rand_vec((size_t) rows * n_embd, rng, 0.5f);
                const auto sg0 = rand_vec((size_t) rows, rng, 1.0f);
                const auto d0 = rand_vec((size_t) rows * n_used * n_embd, rng, 0.5f);
                const auto w0 = rand_vec((size_t) rows * n_used, rng, 0.5f);
                const auto sc0 = rand_vec((size_t) n_exp, rng, 1.0f);
                const auto inj0 = rand_vec((size_t) rows * hc, rng, 1.0f);
                std::vector<int32_t> ids0((size_t) rows * n_used);
                std::uniform_int_distribution<int32_t> id_dist(0, n_exp - 1);
                for (auto& id : ids0) id = id_dist(rng);

                float *dr_ref = nullptr, *dr_fus = nullptr, *dfo_ref = nullptr, *dfo_fus = nullptr;
                float *dsg = nullptr, *dd = nullptr, *dw_ref = nullptr, *dw_fus = nullptr;
                float *dsc = nullptr, *dinj = nullptr, *dtap_ref = nullptr, *dtap_fus = nullptr;
                int32_t* dids = nullptr;
                const size_t tap_stride = (size_t) n_taps * n_embd;
                ck(cudaMalloc(&dr_ref, r0.size() * 4), "m");
                ck(cudaMalloc(&dr_fus, r0.size() * 4), "m");
                ck(cudaMalloc(&dfo_ref, fo0.size() * 4), "m");
                ck(cudaMalloc(&dfo_fus, fo0.size() * 4), "m");
                ck(cudaMalloc(&dsg, sg0.size() * 4), "m");
                ck(cudaMalloc(&dd, d0.size() * 4), "m");
                ck(cudaMalloc(&dw_ref, w0.size() * 4), "m");
                ck(cudaMalloc(&dw_fus, w0.size() * 4), "m");
                ck(cudaMalloc(&dsc, sc0.size() * 4), "m");
                ck(cudaMalloc(&dinj, inj0.size() * 4), "m");
                ck(cudaMalloc(&dids, ids0.size() * 4), "m");
                ck(cudaMalloc(&dtap_ref, (size_t) rows * tap_stride * 4), "m");
                ck(cudaMalloc(&dtap_fus, (size_t) rows * tap_stride * 4), "m");
                ck(cudaMemset(dtap_ref, 0, (size_t) rows * tap_stride * 4), "z");
                ck(cudaMemset(dtap_fus, 0, (size_t) rows * tap_stride * 4), "z");

                ck(cudaMemcpy(dr_ref, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dr_fus, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dfo_ref, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dfo_fus, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dsg, sg0.data(), sg0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dd, d0.data(), d0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dw_ref, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dw_fus, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dsc, sc0.data(), sc0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dinj, inj0.data(), inj0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dids, ids0.data(), ids0.size() * 4, cudaMemcpyHostToDevice), "c");

                // Reference sequence: mul_sigmoid + expert_weights + moe_sum + q4_gr_write (+ CPU tap check)
                mul_sigmoid(dfo_ref, dsg, n_embd, rows, 1, true, st);
                if (use_scale) expert_weights(dw_ref, dsc, dids, rows * n_used, st);
                moe_sum(dd, dw_ref, dfo_ref, n_embd, n_used, rows, st);
                q4_gr_write(dr_ref, dfo_ref, dinj, n_embd, hc, rows, st);

                // Fused single kernel
                const int slot = 2;
                float* tap_ptr = use_tap ? (dtap_fus + (size_t) slot * n_embd) : nullptr;
                q4_moe_combine_gr_write(dr_fus, dfo_fus, dsg, dd, dw_fus, use_scale ? dsc : nullptr, dids, dinj,
                                        tap_ptr, use_tap ? (int64_t) tap_stride : 0, n_embd, n_used, hc, rows, st);
                ck(cudaStreamSynchronize(st), "sync");

                std::vector<float> rr(r0.size()), rf(r0.size());
                ck(cudaMemcpy(rr.data(), dr_ref, rr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(rf.data(), dr_fus, rf.size() * 4, cudaMemcpyDeviceToHost), "c");
                if (rr != rf) {
                    std::fprintf(stderr, "FAIL q4_moe_combine_gr_write r mismatch (rows=%d sc=%d tap=%d): diff=%.2e\n",
                                 rows, (int) use_scale, (int) use_tap, max_diff(rr, rf));
                    std::exit(1);
                }
                if (use_tap) {
                    std::vector<float> tf((size_t) rows * tap_stride);
                    ck(cudaMemcpy(tf.data(), dtap_fus, tf.size() * 4, cudaMemcpyDeviceToHost), "c");
                    for (int t = 0; t < rows; ++t) {
                        for (int i = 0; i < n_embd; ++i) {
                            float s = 0.0f;
                            for (int c = 0; c < hc; ++c) s += rr[((size_t) t * hc + c) * n_embd + i];
                            const float exp_v = s / float(hc);
                            const float got_v = tf[(size_t) t * tap_stride + (size_t) slot * n_embd + i];
                            if (got_v != exp_v) {
                                std::fprintf(stderr, "FAIL q4_moe_combine_gr_write tap mismatch (rows=%d sc=%d): %.6g vs %.6g\n",
                                             rows, (int) use_scale, got_v, exp_v);
                                std::exit(1);
                            }
                        }
                    }
                }
                cudaFree(dr_ref); cudaFree(dr_fus); cudaFree(dfo_ref); cudaFree(dfo_fus);
                cudaFree(dsg); cudaFree(dd); cudaFree(dw_ref); cudaFree(dw_fus);
                cudaFree(dsc); cudaFree(dinj); cudaFree(dids); cudaFree(dtap_ref); cudaFree(dtap_fus);
            }
        }
    }
    std::printf("PASS moe_combine_gr_write (bitwise exact, rows=1/3/8, scale=0/1, tap=0/1)\n");
}

void test_mul_sigmoid_q8_1(std::mt19937& rng, cudaStream_t st) {
    const int head_dim = 256, n_head = 16, d_inner = n_head * head_dim;
    for (int rows : {1, 3, 8}) {
        const auto att0 = rand_vec((size_t) rows * d_inner, rng, 2.0f);
        const auto qg0 = rand_vec((size_t) rows * n_head * 2 * head_dim, rng, 2.0f);
        const size_t q8_b = strata::kernels::native_q8_1_bytes(d_inner, rows);
        float *d_att = nullptr, *d_qg = nullptr;
        void *d_qref = nullptr, *d_qfus = nullptr;
        ck(cudaMalloc(&d_att, att0.size() * 4), "m");
        ck(cudaMalloc(&d_qg, qg0.size() * 4), "m");
        ck(cudaMalloc(&d_qref, q8_b), "m");
        ck(cudaMalloc(&d_qfus, q8_b), "m");
        ck(cudaMemcpy(d_att, att0.data(), att0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_qg, qg0.data(), qg0.size() * 4, cudaMemcpyHostToDevice), "c");

        q4_mul_sigmoid_q8_1(d_att, d_qg, d_qfus, head_dim, n_head, rows, st);
        mul_sigmoid(d_att, d_qg + head_dim, head_dim, rows * n_head, 2 * head_dim, false, st);
        strata::kernels::native_quantize_q8_1(d_att, d_qref, d_inner, rows, st);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<uint8_t> qr(q8_b), qf(q8_b);
        ck(cudaMemcpy(qr.data(), d_qref, q8_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qf.data(), d_qfus, q8_b, cudaMemcpyDeviceToHost), "c");
        if (qr != qf) {
            std::fprintf(stderr, "FAIL q4_mul_sigmoid_q8_1 mismatch (rows=%d)\n", rows);
            std::exit(1);
        }
        cudaFree(d_att); cudaFree(d_qg); cudaFree(d_qref); cudaFree(d_qfus);
    }
    std::printf("PASS mul_sigmoid_q8_1 (bitwise Q8_1 exact, rows=1/3/8)\n");
}
#endif

void test_route_rows_nan_safety(cudaStream_t st) {
    // Regression test for #444: route_rows must NEVER emit out-of-bounds expert IDs (at == n_expert)
    // when router logits contain NaN or +/-INFINITY, and must remain exact on finite logits.
    constexpr int n_expert = 256;
    constexpr int n_used = 8;
    constexpr int rows = 5;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();

    std::vector<float> h_logits((size_t) rows * n_expert, 0.0f);
    // Row 0: all NaN
    for (int e = 0; e < n_expert; ++e) h_logits[0 * n_expert + e] = qnan;
    // Row 1: all -INFINITY
    for (int e = 0; e < n_expert; ++e) h_logits[1 * n_expert + e] = ninf;
    // Row 2: 3 finite entries, rest NaN
    for (int e = 0; e < n_expert; ++e) h_logits[2 * n_expert + e] = qnan;
    h_logits[2 * n_expert + 7] = 2.0f;
    h_logits[2 * n_expert + 42] = 5.0f;
    h_logits[2 * n_expert + 200] = 3.0f;
    // Row 3: +INFINITY + finite
    for (int e = 0; e < n_expert; ++e) h_logits[3 * n_expert + e] = float(e) * 0.01f;
    h_logits[3 * n_expert + 13] = pinf;
    // Row 4: all finite (strictly increasing -> top-8 must be 255..248)
    for (int e = 0; e < n_expert; ++e) h_logits[4 * n_expert + e] = float(e) * 0.05f;

    float *d_logits = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "route d_logits");
    ck(cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t)), "route d_ids");
    ck(cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float)), "route d_w");
    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "route h2d");

    for (int gate : {0, 1, 2, 3}) {
        route_rows(d_logits, n_expert, n_used, rows, gate, 1.0f, nullptr, nullptr, true, 0.0f, d_ids, d_w, st);
        ck(cudaStreamSynchronize(st), "route sync");
        std::vector<int32_t> h_ids((size_t) rows * n_used);
        std::vector<float> h_w((size_t) rows * n_used);
        ck(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "route ids d2h");
        ck(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "route w d2h");
        for (int r = 0; r < rows; ++r) {
            std::vector<uint8_t> seen(n_expert, 0);
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = h_ids[(size_t) r * n_used + k];
                const float wt = h_w[(size_t) r * n_used + k];
                if (id < 0 || id >= n_expert || seen[(size_t) id] || !std::isfinite(wt)) {
                    std::fprintf(stderr, "FAIL route_rows_nan_safety (gate=%d row=%d k=%d): id=%d w=%.6g\n",
                                 gate, r, k, id, wt);
                    std::exit(1);
                }
                seen[(size_t) id] = 1;
            }
        }
        // Row 4 finite check: top-8 experts must be 255, 254, ..., 248 in order
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[(size_t) 4 * n_used + k] != n_expert - 1 - k) {
                std::fprintf(stderr, "FAIL route_rows_nan_safety finite order (gate=%d k=%d): got %d want %d\n",
                             gate, k, h_ids[(size_t) 4 * n_used + k], n_expert - 1 - k);
                std::exit(1);
            }
        }
    }
    cudaFree(d_w);
    cudaFree(d_ids);
    cudaFree(d_logits);
    std::printf("PASS route_rows_nan_safety (gates=0/1/2/3, NaN/-inf/+inf/finite)\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    std::mt19937 rng(42);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    test_gr_kernels(rng, st);
    test_ple_kernels(rng);
    test_qsa_kernels(rng);
    test_gdn_sigmoid(rng);
    test_gdn_decode_fused(rng, st);
#if !defined(STRATA_GPU_METAL)
    test_gr_fused_gemv_and_swiglu(rng, st);
    test_moe_combine_gr_write(rng, st);
    test_mul_sigmoid_q8_1(rng, st);
#endif
    test_route_rows_nan_safety(st);
    ck(cudaStreamDestroy(st), "destroy");
    std::printf("ALL poly_qwen4_test checks PASSED\n");
    return 0;
}

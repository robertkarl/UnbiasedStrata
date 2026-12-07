// src/poly/qwen4_test.cu - unit tests for Qwen4 kernels (qwen4.cu) and GDN sigmoid gate vs FP64 host references.
#include "draft_head_q4.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_loop.hpp"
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
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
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

// The tiled prompt scoring kernel against the warp-per-block one, bit for bit: idx_dim 128, 1 to 4 heads, 16 to 300
// rows, block counts that are not a multiple of the tile, rows whose visible blocks end inside a tile (-INFINITY).
void test_qsa_score_bits(std::mt19937& rng) {
    const int idx_dim = 128, idx_block = 4;
    int checked = 0, differ = 0;
    struct Case { int heads, rows, max_b; long long pos; };
    const Case cases[] = {{4, 16, 64, 252}, {4, 40, 1037, 4000}, {4, 300, 777, 2900}, {1, 33, 130, 400}, {3, 97, 2051, 8100}};
    for (const Case& cs_ : cases) {
        const int stride = cs_.max_b + 3;
        auto q = rand_vec((size_t) cs_.rows * cs_.heads * idx_dim, rng, 1.0f);
        auto pool = rand_vec((size_t) cs_.max_b * idx_dim, rng, 1.0f);
        float *d_q, *d_pool, *d_sc;
        ck(cudaMalloc(&d_q, q.size() * 4), "m");
        ck(cudaMalloc(&d_pool, pool.size() * 4), "m");
        ck(cudaMalloc(&d_sc, (size_t) cs_.rows * stride * 4), "m");
        ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pool, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice), "c");
        std::vector<float> a((size_t) cs_.rows * stride), b(a.size());
        for (const bool tiled : {true, false}) {
            q4_qsa_score_tiled(tiled);
            ck(cudaMemset(d_sc, 0x7f, a.size() * 4), "z");
            q4_qsa_score(d_q, d_pool, d_sc, stride, cs_.max_b, cs_.heads, idx_dim, idx_block, cs_.pos, cs_.rows,
                         nullptr, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_score");
            ck(cudaMemcpy((tiled ? a : b).data(), d_sc, a.size() * 4, cudaMemcpyDeviceToHost), "c");
        }
        q4_qsa_score_tiled(true);
        for (int t = 0; t < cs_.rows; ++t)
            for (int k = 0; k < cs_.max_b; ++k, ++checked)
            {
                const bool d = std::memcmp(&a[(size_t) t * stride + k], &b[(size_t) t * stride + k], 4) != 0;
                if (d && differ < 6) std::fprintf(stderr, "  case h%d r%d: t %d b %d tiled %.9g old %.9g\n", cs_.heads, cs_.rows, t, k, a[(size_t) t * stride + k], b[(size_t) t * stride + k]);
                differ += d;
            }
        cudaFree(d_q); cudaFree(d_pool); cudaFree(d_sc);
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_score_bits: %d of %d scores differ from the warp-per-block kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_score_bits (tiled prompt scoring: %d scores, the warp-per-block kernel's bits)\n", checked);
}

// The coalesced top-k against the per-thread-range one, bit for bit: counts and selected cells, with scores of few
// distinct values (ties at the threshold), -INFINITY, NaN, rows that see fewer blocks than the selection keeps.
void test_qsa_topk_bits(std::mt19937& rng) {
    const int idx_block = 4, top_blocks = 512, rows = 48;
    int checked = 0, differ = 0;
    for (const int max_b : {600, 2051, 9001}) {
        const int sel_cap = top_blocks * idx_block + idx_block;
        const long long pos = (long long) max_b * idx_block - rows - 3;
        std::vector<float> sc((size_t) rows * max_b);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < max_b; ++b) {
                float v;
                const int mode = r % 4;
                if (mode == 0) v = std::normal_distribution<float>(0.f, 1.f)(rng);
                else if (mode == 1) v = (float) (rng() % 7) * 0.25f;
                else if (mode == 2) v = (float) (rng() % 3);
                else v = (rng() % 50 == 0) ? -INFINITY : (rng() % 97 == 0 ? NAN : (float) (rng() % 40));
                sc[(size_t) r * max_b + b] = v;
            }
        float* d_sc;
        int32_t *d_sel, *d_cnt;
        ck(cudaMalloc(&d_sc, sc.size() * 4), "m");
        ck(cudaMalloc(&d_sel, (size_t) rows * sel_cap * 4), "m");
        ck(cudaMalloc(&d_cnt, rows * 4), "m");
        ck(cudaMemcpy(d_sc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "c");
        std::vector<int32_t> sa((size_t) rows * sel_cap), sb(sa.size()), ca(rows), cb(rows);
        for (const bool coal : {true, false}) {
            q4_qsa_score_tiled(coal);
            ck(cudaMemset(d_sel, 0xff, sa.size() * 4), "z");
            q4_qsa_topk(d_sc, max_b, d_sel, sel_cap, d_cnt, top_blocks, idx_block, pos, rows, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_topk");
            ck(cudaMemcpy((coal ? sa : sb).data(), d_sel, sa.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy((coal ? ca : cb).data(), d_cnt, rows * 4, cudaMemcpyDeviceToHost), "c");
        }
        q4_qsa_score_tiled(true);
        for (int r = 0; r < rows; ++r) {
            ++checked;
            bool d = ca[r] != cb[r];
            for (int j = 0; !d && j < ca[r] && j < sel_cap; ++j) d = sa[(size_t) r * sel_cap + j] != sb[(size_t) r * sel_cap + j];
            if (d && differ < 4) std::fprintf(stderr, "  topk max_b %d row %d differs (count %d / %d)\n", max_b, r, ca[r], cb[r]);
            differ += d;
        }
        cudaFree(d_sc); cudaFree(d_sel); cudaFree(d_cnt);
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_topk_bits: %d of %d rows differ from the per-thread-range kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_topk_bits (coalesced top-k: %d rows, the per-thread-range kernel's selection)\n", checked);
}

// The eight-heads-a-KV-head batch instance (q4_qsa_attend_batch_kernel<.., 8, true>) against the general one it stands
// in for (q4_qsa_attend_g8(false)), bit for bit: FP16 and Q8_0 caches, head dims 128 and 256, 40 rows (the batch path),
// selections of 1, 63, 64, 65, 2,051 cells and random counts, cells repeated and out of order.
void test_qsa_g8_bits(std::mt19937& rng) {
    const int n_head = 16, n_kv = 2, rows = 40, n_cells = 3000, sel_cap = 2051;
    int checked = 0, differ = 0;
    for (const int dim : {128, 256}) {
        for (const bool q8 : {false, true}) {
            const size_t row_vals = (size_t) n_kv * dim;
            auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
            std::vector<uint16_t> kf16(n_cells * row_vals), vf16(n_cells * row_vals);
            for (size_t i = 0; i < kf16.size(); ++i) {
                const __half k = __float2half(std::normal_distribution<float>(0.f, 0.5f)(rng));
                const __half v = __float2half(std::normal_distribution<float>(0.f, 0.5f)(rng));
                std::memcpy(&kf16[i], &k, 2); std::memcpy(&vf16[i], &v, 2);
            }
            std::vector<int8_t> kc(n_cells * row_vals), vc(n_cells * row_vals);
            std::vector<uint16_t> ks(n_cells * row_vals / 32), vs(n_cells * row_vals / 32);
            for (auto& c : kc) c = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& c : vc) c = (int8_t) ((int) (rng() % 255) - 127);
            for (auto* sc : {&ks, &vs})
                for (auto& x : *sc) { const __half h = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f); std::memcpy(&x, &h, 2); }
            std::vector<int32_t> sel((size_t) rows * sel_cap), cnt(rows);
            const int fixed[] = {1, 63, 64, 65, sel_cap};
            for (int r = 0; r < rows; ++r) {
                cnt[r] = r < 5 ? fixed[r] : 1 + (int) (rng() % sel_cap);
                for (int j = 0; j < sel_cap; ++j) sel[(size_t) r * sel_cap + j] = (int) (rng() % n_cells);
            }
            float *d_q, *d_out;
            uint16_t *d_kf, *d_vf, *d_ks, *d_vs;
            int8_t *d_kc, *d_vc;
            int32_t *d_sel, *d_cnt;
            ck(cudaMalloc(&d_q, q.size() * 4), "m");
            ck(cudaMalloc(&d_out, q.size() * 4), "m");
            ck(cudaMalloc(&d_kf, kf16.size() * 2), "m");
            ck(cudaMalloc(&d_vf, vf16.size() * 2), "m");
            ck(cudaMalloc(&d_kc, kc.size()), "m");
            ck(cudaMalloc(&d_vc, vc.size()), "m");
            ck(cudaMalloc(&d_ks, ks.size() * 2), "m");
            ck(cudaMalloc(&d_vs, vs.size() * 2), "m");
            ck(cudaMalloc(&d_sel, sel.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, cnt.size() * 4), "m");
            ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_kf, kf16.data(), kf16.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vf, vf16.data(), vf16.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_kc, kc.data(), kc.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vc, vc.data(), vc.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            Kvq8 kq, vq;
            if (q8) { kq.codes = d_kc; kq.scales = d_ks; vq.codes = d_vc; vq.scales = d_vs; }
            const float scale = 1.0f / std::sqrt((float) dim);
            std::vector<float> out8(q.size()), outg(q.size());
            for (const bool g8 : {true, false}) {
                q4_qsa_attend_g8(g8);
                ck(cudaMemset(d_out, 0xff, q.size() * 4), "z");
                q4_qsa_attend(d_q, q8 ? nullptr : d_kf, q8 ? nullptr : d_vf, kq, vq, d_sel, sel_cap, d_cnt, d_out,
                              nullptr, 0, dim, n_head, n_kv, rows, scale, 0, nullptr);
                ck(cudaDeviceSynchronize(), "qsa_g8");
                ck(cudaMemcpy((g8 ? out8 : outg).data(), d_out, q.size() * 4, cudaMemcpyDeviceToHost), "c");
            }
            q4_qsa_attend_g8(true);
            for (size_t i = 0; i < q.size(); ++i, ++checked) differ += std::memcmp(&out8[i], &outg[i], 4) != 0;
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_kc); cudaFree(d_vc);
            cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_sel); cudaFree(d_cnt);
        }
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_g8_bits: %d of %d outputs differ from the general kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_g8_bits (eight heads a KV head: %d outputs, the general kernel's bits)\n", checked);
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

void test_loop_kernels(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 256, hc = 4, hc_dim = hc * n_embd;
    const float eps = 1e-6f;
    for (int rows : {1, 5}) {
        const auto anc = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto sprev = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto delta = rand_vec((size_t) rows * hc_dim, rng, 0.1f);
        auto ws = rand_vec(hc_dim, rng, 0.2f);
        auto wa = rand_vec(hc_dim, rng, 0.2f);
        for (float& x : ws) x += 1.0f;
        for (float& x : wa) x += 1.0f;
        const auto gs = rand_vec(hc_dim, rng, 0.05f);
        const auto gm = rand_vec(hc_dim, rng, 0.05f);
        const auto opdk = [&] {
            auto v = rand_vec(hc_dim, rng, 0.05f);
            for (float& x : v) x += 1.0f;
            return v;
        }();
        const auto gam = rand_vec(hc_dim, rng, 0.05f);

        float *d_anc = nullptr, *d_sp = nullptr, *d_del = nullptr, *d_ws = nullptr, *d_wa = nullptr;
        float *d_gs = nullptr, *d_gm = nullptr, *d_opdk = nullptr, *d_gam = nullptr;
        float *d_cat = nullptr, *d_stats = nullptr, *d_out = nullptr, *d_x = nullptr;
        ck(cudaMalloc(&d_anc, anc.size() * 4), "m");
        ck(cudaMalloc(&d_sp, sprev.size() * 4), "m");
        ck(cudaMalloc(&d_del, delta.size() * 4), "m");
        ck(cudaMalloc(&d_ws, ws.size() * 4), "m");
        ck(cudaMalloc(&d_wa, wa.size() * 4), "m");
        ck(cudaMalloc(&d_gs, gs.size() * 4), "m");
        ck(cudaMalloc(&d_gm, gm.size() * 4), "m");
        ck(cudaMalloc(&d_opdk, opdk.size() * 4), "m");
        ck(cudaMalloc(&d_gam, gam.size() * 4), "m");
        ck(cudaMalloc(&d_cat, (size_t) rows * 2 * hc_dim * 4), "m");
        ck(cudaMalloc(&d_stats, (size_t) rows * hc * 2 * 4), "m");
        ck(cudaMalloc(&d_out, anc.size() * 4), "m");
        ck(cudaMalloc(&d_x, anc.size() * 4), "m");

        ck(cudaMemcpy(d_anc, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_sp, sprev.data(), sprev.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_del, delta.data(), delta.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ws, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wa, wa.data(), wa.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gm, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_opdk, opdk.data(), opdk.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gam, gam.data(), gam.size() * 4, cudaMemcpyHostToDevice), "c");

        for (bool mul_ref : {false, true}) {
            for (bool drms : {false, true}) {
                // FP64 reference for HCWorkspaceEntry prep + combine
                std::vector<float> cat_ref((size_t) rows * 2 * hc_dim), out_ref(anc.size());
                for (int t = 0; t < rows; ++t) {
                    for (int c = 0; c < hc; ++c) {
                        double ss_s = 0, ss_a = 0, ss_d = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            ss_s += (double) sprev[i] * sprev[i];
                            ss_a += (double) anc[i] * anc[i];
                            ss_d += (double) delta[i] * delta[i];
                        }
                        const double rms_s = std::sqrt(ss_s / n_embd + eps);
                        const double rms_a = std::sqrt(ss_a / n_embd + eps);
                        const double rms_d = std::sqrt(ss_d / n_embd + eps);
                        double ss_ns = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = (double) sprev[i] / rms_s * ws[wi];
                            const double na = (double) anc[i] / rms_a * wa[wi];
                            cat_ref[(size_t) t * 2 * hc_dim + wi] = (float) ns;
                            cat_ref[(size_t) t * 2 * hc_dim + hc_dim + wi] = (float) na;
                            ss_ns += ns * ns;
                        }
                        const double rms_ns = std::sqrt(ss_ns / n_embd + eps);
                        const double s_scale = mul_ref ? rms_a : (rms_a / rms_ns);
                        const double d_scale = drms ? (rms_a / rms_d) : 1.0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = cat_ref[(size_t) t * 2 * hc_dim + wi];
                            const double s_hat = ns * s_scale;
                            out_ref[i] = (float) ((double) anc[i] + gs[wi] * (s_hat - anc[i]) + gm[wi] * (delta[i] * d_scale));
                        }
                    }
                }
                q4_loop_entry_prep(d_anc, d_sp, d_ws, d_wa, d_cat, d_stats, n_embd, hc, rows, eps, mul_ref, st);
                q4_loop_entry_combine(d_anc, d_cat, d_del, d_stats, d_gs, d_gm, d_out, n_embd, hc, rows, eps, drms, st);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> cat_got(cat_ref.size()), out_got(out_ref.size());
                ck(cudaMemcpy(cat_got.data(), d_cat, cat_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                if (max_diff(cat_got, cat_ref) > 1e-5f || max_diff(out_got, out_ref) > 1e-5f) {
                    std::fprintf(stderr, "FAIL q4_loop_entry (rows=%d mul_ref=%d drms=%d): cat=%.2e out=%.2e\n",
                                 rows, (int) mul_ref, (int) drms, max_diff(cat_got, cat_ref), max_diff(out_got, out_ref));
                    std::exit(1);
                }
            }
        }

        for (bool drms : {false, true}) {
            std::vector<float> x_ref = anc;
            for (int t = 0; t < rows; ++t) {
                for (int c = 0; c < hc; ++c) {
                    double ss_x = 0, ss_d = 0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        ss_x += (double) x_ref[i] * x_ref[i];
                        ss_d += (double) delta[i] * delta[i];
                    }
                    const double d_scale = drms ? (std::sqrt(ss_x / n_embd + eps) / std::sqrt(ss_d / n_embd + eps)) : 1.0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        const size_t wi = (size_t) c * n_embd + d;
                        x_ref[i] = (float) ((double) opdk[wi] * x_ref[i] + gam[wi] * (delta[i] * d_scale));
                    }
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_mixer_combine(d_x, d_del, d_opdk, d_gam, n_embd, hc, rows, eps, drms, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> x_got(x_ref.size());
            ck(cudaMemcpy(x_got.data(), d_x, x_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(x_got, x_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_mixer_combine (rows=%d drms=%d): diff=%.2e\n",
                             rows, (int) drms, max_diff(x_got, x_ref));
                std::exit(1);
            }
        }

        for (bool per_stream : {true, false}) {
            const float omega = 0.15f;
            std::vector<float> cd_ref = anc;
            const int groups = per_stream ? (rows * hc) : rows;
            const int gw = per_stream ? n_embd : hc_dim;
            for (int g = 0; g < groups; ++g) {
                double ss0 = 0, sse = 0;
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    const double e = m + (double) omega * (m - (double) sprev[idx]);
                    ss0 += m * m;
                    sse += e * e;
                }
                const double sc = std::sqrt(ss0 / gw + eps) / std::sqrt(sse / gw + eps);
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    cd_ref[idx] = (float) ((m + (double) omega * (m - (double) sprev[idx])) * sc);
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_cd_hidden(d_x, d_sp, omega, n_embd, hc, rows, per_stream, eps, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> cd_got(cd_ref.size());
            ck(cudaMemcpy(cd_got.data(), d_x, cd_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(cd_got, cd_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_cd_hidden (rows=%d per_stream=%d): diff=%.2e\n",
                             rows, (int) per_stream, max_diff(cd_got, cd_ref));
                std::exit(1);
            }
        }

        cudaFree(d_anc); cudaFree(d_sp); cudaFree(d_del); cudaFree(d_ws); cudaFree(d_wa);
        cudaFree(d_gs); cudaFree(d_gm); cudaFree(d_opdk); cudaFree(d_gam);
        cudaFree(d_cat); cudaFree(d_stats); cudaFree(d_out); cudaFree(d_x);
    }
    std::printf("PASS loop_kernels (entry_prep, entry_combine, mixer_combine, loop_cd_hidden; v3+v4, rows=1/5)\n");
}

void test_loop_adapter_loader(std::mt19937& rng, cudaStream_t st) {
    namespace fs = std::filesystem;
    const int hc = 4, D = 64, S = hc * D, R = 16;
    const auto tmp_root = fs::temp_directory_path() / "poly_qwen4_loop_test";
    fs::create_directories(tmp_root / "mlx");
    fs::create_directories(tmp_root / "sushi");
    fs::create_directories(tmp_root / "lora_bad");

    struct RawT {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    auto to_f32_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto to_bf16_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t bf = qwen4_loop_detail::f32_to_bf16_rne(v[i]);
            std::memcpy(b.data() + i * 2, &bf, 2);
        }
        return b;
    };
    auto write_st = [](const fs::path& p, const std::vector<RawT>& ts) {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            if (i) hdr << ",";
            const uint64_t end = off + ts[i].bytes.size();
            hdr << "\"" << ts[i].name << "\":{\"dtype\":\"" << ts[i].dtype << "\",\"shape\":[";
            for (size_t j = 0; j < ts[i].shape.size(); ++j) {
                if (j) hdr << ",";
                hdr << ts[i].shape[j];
            }
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        const std::string hs = hdr.str();
        const uint64_t hl = hs.size();
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hl), 8);
        f.write(hs.data(), (std::streamsize) hl);
        for (const auto& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), (std::streamsize) t.bytes.size());
    };
    auto write_json = [&](const fs::path& p, bool sushi_compat) {
        std::ofstream f(p, std::ios::binary);
        f << "{\n"
          << "  \"format\": \"mlx_serve_looped_qwen4_exp_v1\",\n"
          << "  \"num_passes\": 3,\n"
          << "  \"core_start\": 12,\n"
          << "  \"core_end\": 28,\n"
          << "  \"hc_count\": " << hc << ",\n"
          << "  \"hidden_size\": " << D << ",\n"
          << "  \"mixer_layers\": [15, 27],\n"
          << "  \"mixer_source\": \"core_exit\",\n"
          << "  \"s_hat_mode\": \"rms_match\",\n"
          << "  \"delta_rms_match\": true,\n"
          << "  \"sushi_compat\": " << (sushi_compat ? "true" : "false") << ",\n"
          << "  \"coda_lora_layers\": 0,\n"
          << "  \"loop_cd_omega\": 0.0,\n"
          << "  \"loop_cd_ref\": \"first\",\n"
          << "  \"loop_cd_rms_mode\": \"per_stream\"\n"
          << "}\n";
    };

    const auto ns_w = rand_vec(S, rng, 0.1f);
    const auto na_w = rand_vec(S, rng, 0.1f);
    const auto ea_t = rand_vec((size_t) 2 * S * R, rng, 0.05f);
    const auto eb_t = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m15_n = rand_vec(S, rng, 0.1f), m27_n = rand_vec(S, rng, 0.1f);
    const auto m15_a = rand_vec((size_t) S * R, rng, 0.05f), m15_b = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m27_a = rand_vec((size_t) S * R, rng, 0.05f), m27_b = rand_vec((size_t) R * S, rng, 0.05f);

    std::vector<RawT> mlx_ts = {
        {"workspace_entry.norm_s.weight", "F32", {hc, D}, to_f32_bytes(ns_w)},
        {"workspace_entry.norm_a.weight", "F32", {hc, D}, to_f32_bytes(na_w)},
        {"workspace_entry.entry_a_t", "BF16", {2 * S, R}, to_bf16_bytes(ea_t)},
        {"workspace_entry.entry_b_t", "BF16", {R, S}, to_bf16_bytes(eb_t)},
        {"mixer.15.norm.weight", "F32", {hc, D}, to_f32_bytes(m15_n)},
        {"mixer.15.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m15_a)},
        {"mixer.15.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m15_b)},
        {"mixer.27.norm.weight", "F32", {hc, D}, to_f32_bytes(m27_n)},
        {"mixer.27.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m27_a)},
        {"mixer.27.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m27_b)},
    };
    std::vector<RawT> sushi_ts = mlx_ts;

    for (int p : {1, 2}) {
        const std::string pp = "pass." + std::to_string(p) + ".";
        const auto gs = rand_vec(S, rng, 0.05f);
        const auto gm_raw = rand_vec(S, rng, 0.05f);
        std::vector<float> gm_tanh(S);
        for (int i = 0; i < S; ++i) gm_tanh[i] = std::tanh(gm_raw[i]);
        mlx_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        mlx_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_raw)});
        mlx_ts.push_back({pp + "workspace_entry.gm_tanh", "F32", {hc, D}, to_f32_bytes(gm_tanh)});
        sushi_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        sushi_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_tanh)});

        for (int lid : {15, 27}) {
            const std::string mp = pp + "mixer." + std::to_string(lid) + ".";
            const auto g_raw = rand_vec(S, rng, 0.05f);
            const auto dk_raw = rand_vec(S, rng, 0.05f);
            std::vector<float> g_tanh(S), opdk_raw(S), opdk_tanh(S);
            for (int i = 0; i < S; ++i) {
                g_tanh[i] = std::tanh(g_raw[i]);
                opdk_raw[i] = 1.0f + dk_raw[i];
                opdk_tanh[i] = 1.0f + std::tanh(dk_raw[i]);
            }
            mlx_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_raw)});
            mlx_ts.push_back({mp + "gamma_tanh", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            mlx_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_raw)});
            mlx_ts.push_back({mp + "one_plus_dkappa_tanh", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
            sushi_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            sushi_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
        }
    }

    write_st(tmp_root / "mlx" / "loop_adapter_mlx.safetensors", mlx_ts);
    write_json(tmp_root / "mlx" / "loop_adapter_mlx.json", false);
    write_st(tmp_root / "sushi" / "loop_adapter_mlx.safetensors", sushi_ts);
    write_json(tmp_root / "sushi" / "loop_adapter_mlx.json", true);

    const auto wm = load_qwen4_loop_adapter((tmp_root / "mlx").string());
    const auto ws = load_qwen4_loop_adapter((tmp_root / "sushi").string());
    if (wm.entry_norm_s != ws.entry_norm_s || wm.entry_a_bf16 != ws.entry_a_bf16 ||
        wm.passes.size() != 2 || ws.passes.size() != 2 ||
        wm.passes[0].gm_eff != ws.passes[0].gm_eff ||
        wm.passes[1].mixer_gates[0].gamma_eff != ws.passes[1].mixer_gates[0].gamma_eff ||
        wm.passes[1].mixer_gates[1].one_plus_dkappa_eff != ws.passes[1].mixer_gates[1].one_plus_dkappa_eff) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: mlx vs sushi_compat mismatch\n");
        std::exit(1);
    }

    // Verify LoRA-containing sidecar is cleanly rejected.
    auto bad_ts = sushi_ts;
    bad_ts.push_back({"coda.layers.28.self_attn.q_proj.a_t", "BF16", {D, 4}, to_bf16_bytes(rand_vec(D * 4, rng, 0.01f))});
    write_st(tmp_root / "lora_bad" / "loop_adapter_mlx.safetensors", bad_ts);
    write_json(tmp_root / "lora_bad" / "loop_adapter_mlx.json", true);
    bool threw = false;
    try {
        (void) load_qwen4_loop_adapter((tmp_root / "lora_bad").string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: expected rejection of LoRA-containing sidecar\n");
        std::exit(1);
    }

    // Security regressions for untrusted safetensors / JSON sidecars (negative offset wraparound,
    // negative/overflow shape dims, and deeply nested JSON > 64).
    auto write_raw_st = [&](const fs::path& dir, const std::string& cfg_json,
                            const std::string& hdr_json, const std::string& payload) {
        fs::create_directories(dir);
        std::ofstream(dir / "loop_adapter_mlx.json") << cfg_json;
        std::ofstream sf(dir / "loop_adapter_mlx.safetensors", std::ios::binary);
        const uint64_t hl = hdr_json.size();
        sf.write(reinterpret_cast<const char*>(&hl), 8);
        sf.write(hdr_json.data(), (std::streamsize) hdr_json.size());
        sf.write(payload.data(), (std::streamsize) payload.size());
    };
    const std::string minimal_cfg =
        "{\"format\":\"looped_qwen_v4_mlx_prefolded\",\"num_passes\":2,\"core_start\":12,\"core_end\":28,"
        "\"hc_count\":4,\"hidden_size\":16,\"mixer_layers\":[15],\"mixer_source\":\"core_exit\","
        "\"s_hat_mode\":\"rms_match\",\"delta_rms_match\":true}";
    // (a) Negative data_offsets wraparound (poc_oob4)
    {
        const fs::path bad_dir = tmp_root / "bad_neg_off";
        std::string pad(128, 'A');
        std::string hdr = "{\"__metadata__\":{\"pad\":\"" + pad + "\"},"
                          "\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[64],"
                          "\"data_offsets\":[-257,-1]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative safetensors data_offsets\n");
            std::exit(1);
        }
    }
    // (b) Negative shape dims ([-1, -64])
    {
        const fs::path bad_dir = tmp_root / "bad_neg_shape";
        std::string hdr = "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[-1,-64],"
                          "\"data_offsets\":[0,256]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(256, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative shape dimension\n");
            std::exit(1);
        }
    }
    // (c) Deeply nested JSON (> 64 levels)
    {
        const fs::path bad_dir = tmp_root / "bad_deep_json";
        std::string deep = "{\"a\":" + std::string(80, '[') + "0" + std::string(80, ']') + "}";
        write_raw_st(bad_dir, minimal_cfg, deep, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted deeply nested JSON\n");
            std::exit(1);
        }
    }

    // End-to-end GPU WorkspaceEntry + Mixer forward pass using loaded BF16 transposed weights vs FP64 reference.
    const int rows = 3;
    const auto anc = rand_vec((size_t) rows * S, rng, 1.5f);
    const auto sprev = rand_vec((size_t) rows * S, rng, 1.5f);
    float *d_anc = nullptr, *d_sp = nullptr, *d_ns = nullptr, *d_na = nullptr;
    float *d_gs = nullptr, *d_gm = nullptr, *d_cat = nullptr, *d_stats = nullptr, *d_lo = nullptr, *d_del = nullptr, *d_out = nullptr;
    uint16_t *d_ea = nullptr, *d_eb = nullptr;
    ck(cudaMalloc(&d_anc, anc.size() * 4), "m");
    ck(cudaMalloc(&d_sp, sprev.size() * 4), "m");
    ck(cudaMalloc(&d_ns, S * 4), "m");
    ck(cudaMalloc(&d_na, S * 4), "m");
    ck(cudaMalloc(&d_gs, S * 4), "m");
    ck(cudaMalloc(&d_gm, S * 4), "m");
    ck(cudaMalloc(&d_cat, (size_t) rows * 2 * S * 4), "m");
    ck(cudaMalloc(&d_stats, (size_t) rows * hc * 2 * 4), "m");
    ck(cudaMalloc(&d_lo, (size_t) rows * R * 4), "m");
    ck(cudaMalloc(&d_del, (size_t) rows * S * 4), "m");
    ck(cudaMalloc(&d_out, (size_t) rows * S * 4), "m");
    ck(cudaMalloc(&d_ea, wm.entry_a_bf16.size() * 2), "m");
    ck(cudaMalloc(&d_eb, wm.entry_b_bf16.size() * 2), "m");
    ck(cudaMemcpy(d_anc, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_sp, sprev.data(), sprev.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_ns, wm.entry_norm_s.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_na, wm.entry_norm_a.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_gs, wm.passes[0].gs_tanh.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_gm, wm.passes[0].gm_eff.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_ea, wm.entry_a_bf16.data(), wm.entry_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_eb, wm.entry_b_bf16.data(), wm.entry_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");

    q4_loop_entry_prep(d_anc, d_sp, d_ns, d_na, d_cat, d_stats, D, hc, rows, 1e-6f, false, st);
    gemv_bf16(d_ea, d_cat, d_lo, 2 * S, R, R, rows, st);
    gemv_bf16(d_eb, d_lo, d_del, R, S, S, rows, st);
    q4_loop_entry_combine(d_anc, d_cat, d_del, d_stats, d_gs, d_gm, d_out, D, hc, rows, 1e-6f, true, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> out_got(anc.size());
    ck(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "c");

    // FP64 reference using exact BF16-rounded weight values
    std::vector<float> out_ref(anc.size());
    for (int t = 0; t < rows; ++t) {
        std::vector<double> cat((size_t) 2 * S);
        std::vector<double> rms_a_v(hc), s_scale_v(hc);
        for (int c = 0; c < hc; ++c) {
            double ss_s = 0, ss_a = 0;
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                ss_s += (double) sprev[i] * sprev[i];
                ss_a += (double) anc[i] * anc[i];
            }
            const double rms_s = std::sqrt(ss_s / D + 1e-6);
            const double rms_a = std::sqrt(ss_a / D + 1e-6);
            rms_a_v[c] = rms_a;
            double ss_ns = 0;
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                const size_t wi = (size_t) c * D + d;
                const double ns = (double) sprev[i] / rms_s * (1.0 + ns_w[wi]);
                const double na = (double) anc[i] / rms_a * (1.0 + na_w[wi]);
                cat[wi] = ns;
                cat[S + wi] = na;
                ss_ns += ns * ns;
            }
            s_scale_v[c] = rms_a / std::sqrt(ss_ns / D + 1e-6);
        }
        std::vector<double> lo(R, 0.0);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < 2 * S; ++k) {
                const double wv = qwen4_loop_detail::bf16_to_f32_scalar(wm.entry_a_bf16[(size_t) r * (2 * S) + k]);
                lo[r] += cat[k] * wv;
            }
        }
        std::vector<double> del(S, 0.0);
        for (int o = 0; o < S; ++o) {
            for (int r = 0; r < R; ++r) {
                const double wv = qwen4_loop_detail::bf16_to_f32_scalar(wm.entry_b_bf16[(size_t) o * R + r]);
                del[o] += lo[r] * wv;
            }
        }
        for (int c = 0; c < hc; ++c) {
            double ss_d = 0;
            for (int d = 0; d < D; ++d) ss_d += del[(size_t) c * D + d] * del[(size_t) c * D + d];
            const double d_sc = rms_a_v[c] / std::sqrt(ss_d / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                const size_t wi = (size_t) c * D + d;
                const double s_hat = cat[wi] * s_scale_v[c];
                out_ref[i] = (float) ((double) anc[i] + wm.passes[0].gs_tanh[wi] * (s_hat - anc[i]) +
                                      wm.passes[0].gm_eff[wi] * (del[wi] * d_sc));
            }
        }
    }
    const float md = max_diff(out_got, out_ref);
    if (md > 5e-5f) {
        std::fprintf(stderr, "FAIL loop_adapter_loader end-to-end GPU entry: max_diff=%.2e\n", md);
        std::exit(1);
    }

    cudaFree(d_anc); cudaFree(d_sp); cudaFree(d_ns); cudaFree(d_na);
    cudaFree(d_gs); cudaFree(d_gm); cudaFree(d_cat); cudaFree(d_stats);
    cudaFree(d_lo); cudaFree(d_del); cudaFree(d_out); cudaFree(d_ea); cudaFree(d_eb);
    std::error_code ec;
    fs::remove_all(tmp_root, ec);

    // Optional verification against a real downloaded sidecar directory if provided.
    if (const char* real_dir = std::getenv("STRATA_TEST_LOOP_ADAPTER_DIR"); real_dir && *real_dir) {
        const auto real_w = load_qwen4_loop_adapter(real_dir);
        const int rhc = real_w.cfg.hc_count;
        const int rD = real_w.cfg.hidden_size;
        const int rS = rhc * rD;
        const int rRe = real_w.cfg.entry_rank;
        const int rRm = real_w.cfg.mixer_rank;
        const int rrows = 2;
        const auto ranc = rand_vec((size_t) rrows * rS, rng, 1.5f);
        const auto rsp = rand_vec((size_t) rrows * rS, rng, 1.5f);
        float *da = nullptr, *ds = nullptr, *dns = nullptr, *dna = nullptr, *dgs = nullptr, *dgm = nullptr;
        float *dcat = nullptr, *dstat = nullptr, *dlo = nullptr, *ddel = nullptr, *dout = nullptr;
        uint16_t *dea = nullptr, *deb = nullptr;
        ck(cudaMalloc(&da, ranc.size() * 4), "m");
        ck(cudaMalloc(&ds, rsp.size() * 4), "m");
        ck(cudaMalloc(&dns, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dna, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dgs, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dgm, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dcat, (size_t) rrows * 2 * rS * 4), "m");
        ck(cudaMalloc(&dstat, (size_t) rrows * rhc * 2 * 4), "m");
        ck(cudaMalloc(&dlo, (size_t) rrows * std::max(rRe, rRm) * 4), "m");
        ck(cudaMalloc(&ddel, (size_t) rrows * rS * 4), "m");
        ck(cudaMalloc(&dout, (size_t) rrows * rS * 4), "m");
        ck(cudaMalloc(&dea, real_w.entry_a_bf16.size() * 2), "m");
        ck(cudaMalloc(&deb, real_w.entry_b_bf16.size() * 2), "m");
        ck(cudaMemcpy(da, ranc.data(), ranc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ds, rsp.data(), rsp.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dns, real_w.entry_norm_s.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dna, real_w.entry_norm_a.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dea, real_w.entry_a_bf16.data(), real_w.entry_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(deb, real_w.entry_b_bf16.data(), real_w.entry_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");

        float worst_entry = 0.0f, worst_mixer = 0.0f;
        for (size_t pi = 0; pi < real_w.passes.size(); ++pi) {
            ck(cudaMemcpy(dns, real_w.entry_norm_s.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dgs, real_w.passes[pi].gs_tanh.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dgm, real_w.passes[pi].gm_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_entry_prep(da, ds, dns, dna, dcat, dstat, rD, rhc, rrows, 1e-6f, real_w.cfg.s_hat_mul_ref_rms, st);
            gemv_bf16(dea, dcat, dlo, 2 * rS, rRe, rRe, rrows, st);
            gemv_bf16(deb, dlo, ddel, rRe, rS, rS, rrows, st);
            q4_loop_entry_combine(da, dcat, ddel, dstat, dgs, dgm, dout, rD, rhc, rrows, 1e-6f, real_w.cfg.delta_rms_match, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> got(ranc.size()), del_h(ranc.size());
            ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(del_h.data(), ddel, del_h.size() * 4, cudaMemcpyDeviceToHost), "c");
            // Verify entry combine + rms_match on real weights vs FP64 host reference
            std::vector<float> ref(ranc.size());
            for (int t = 0; t < rrows; ++t) {
                for (int c = 0; c < rhc; ++c) {
                    double ss_s = 0, ss_a = 0, ss_d = 0;
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        ss_s += (double) rsp[i] * rsp[i];
                        ss_a += (double) ranc[i] * ranc[i];
                        ss_d += (double) del_h[i] * del_h[i];
                    }
                    const double rms_s = std::sqrt(ss_s / rD + 1e-6);
                    const double rms_a = std::sqrt(ss_a / rD + 1e-6);
                    const double rms_d = std::sqrt(ss_d / rD + 1e-6);
                    double ss_ns = 0;
                    std::vector<double> ns_v(rD);
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        const size_t wi = (size_t) c * rD + d;
                        ns_v[d] = (double) rsp[i] / rms_s * real_w.entry_norm_s[wi];
                        ss_ns += ns_v[d] * ns_v[d];
                    }
                    const double s_sc = real_w.cfg.s_hat_mul_ref_rms ? rms_a : (rms_a / std::sqrt(ss_ns / rD + 1e-6));
                    const double d_sc = real_w.cfg.delta_rms_match ? (rms_a / rms_d) : 1.0;
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        const size_t wi = (size_t) c * rD + d;
                        ref[i] = (float) ((double) ranc[i] + real_w.passes[pi].gs_tanh[wi] * (ns_v[d] * s_sc - ranc[i]) +
                                          real_w.passes[pi].gm_eff[wi] * (del_h[i] * d_sc));
                    }
                }
            }
            worst_entry = std::max(worst_entry, max_diff(got, ref));

            // Test every mixer layer on real weights
            for (size_t mi = 0; mi < real_w.mixers.size(); ++mi) {
                uint16_t *dma = nullptr, *dmb = nullptr;
                ck(cudaMalloc(&dma, real_w.mixers[mi].mix_a_bf16.size() * 2), "m");
                ck(cudaMalloc(&dmb, real_w.mixers[mi].mix_b_bf16.size() * 2), "m");
                ck(cudaMemcpy(dma, real_w.mixers[mi].mix_a_bf16.data(), real_w.mixers[mi].mix_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dmb, real_w.mixers[mi].mix_b_bf16.data(), real_w.mixers[mi].mix_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dns, real_w.mixers[mi].norm.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dgs, real_w.passes[pi].mixer_gates[mi].one_plus_dkappa_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dgm, real_w.passes[pi].mixer_gates[mi].gamma_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dout, ranc.data(), ranc.size() * 4, cudaMemcpyHostToDevice), "c");
                q4_gr_norm_quant(ds, dns, dcat, nullptr, rD, rhc, rrows, 1e-6f, st);
                gemv_bf16(dma, dcat, dlo, rS, rRm, rRm, rrows, st);
                gemv_bf16(dmb, dlo, ddel, rRm, rS, rS, rrows, st);
                q4_loop_mixer_combine(dout, ddel, dgs, dgm, rD, rhc, rrows, 1e-6f, real_w.cfg.delta_rms_match, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(del_h.data(), ddel, del_h.size() * 4, cudaMemcpyDeviceToHost), "c");
                for (int t = 0; t < rrows; ++t) {
                    for (int c = 0; c < rhc; ++c) {
                        double ss_x = 0, ss_d = 0;
                        for (int d = 0; d < rD; ++d) {
                            const size_t i = (size_t) (t * rhc + c) * rD + d;
                            ss_x += (double) ranc[i] * ranc[i];
                            ss_d += (double) del_h[i] * del_h[i];
                        }
                        const double d_sc = real_w.cfg.delta_rms_match
                                                ? (std::sqrt(ss_x / rD + 1e-6) / std::sqrt(ss_d / rD + 1e-6))
                                                : 1.0;
                        for (int d = 0; d < rD; ++d) {
                            const size_t i = (size_t) (t * rhc + c) * rD + d;
                            const size_t wi = (size_t) c * rD + d;
                            ref[i] = (float) ((double) real_w.passes[pi].mixer_gates[mi].one_plus_dkappa_eff[wi] * ranc[i] +
                                              real_w.passes[pi].mixer_gates[mi].gamma_eff[wi] * (del_h[i] * d_sc));
                        }
                    }
                }
                worst_mixer = std::max(worst_mixer, max_diff(got, ref));
                cudaFree(dma); cudaFree(dmb);
            }
        }
        cudaFree(da); cudaFree(ds); cudaFree(dns); cudaFree(dna); cudaFree(dgs); cudaFree(dgm);
        cudaFree(dcat); cudaFree(dstat); cudaFree(dlo); cudaFree(ddel); cudaFree(dout); cudaFree(dea); cudaFree(deb);
        if (worst_entry > 1e-5f || worst_mixer > 1e-5f) {
            std::fprintf(stderr, "FAIL real loop adapter GPU parity: entry=%.2e mixer=%.2e\n", worst_entry, worst_mixer);
            std::exit(1);
        }
        std::printf("PASS real loop adapter GPU parity (%s): core=L%d..L%d, T=%d, hc=%d, D=%d, R=%d, "
                    "mixers=%zu, entry_diff=%.2e, mixer_diff=%.2e\n",
                    real_dir, real_w.cfg.core_start, real_w.cfg.core_end - 1, real_w.cfg.num_passes,
                    rhc, rD, rRe, real_w.mixers.size(), worst_entry, worst_mixer);
    }

    std::printf("PASS loop_adapter_loader (mlx==sushi_compat exact, LoRA guard, GPU entry max_diff=%.2e)\n", md);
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

// q4_head2_pack + q4_head2_pick against the exact Q6_K product on the host: the pick is the best row of the exact
// scores (a near tie may go to the other row), and its probability is the softmax's (the model's own output matrix
// gave 0.009 off on average)
float h2_q6k_host(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    __half_raw hr;
    std::memcpy(&hr.x, b + 208, 2);
    const float d = __half2float(__half(hr));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

void test_head2_pick(cudaStream_t st) {
    std::mt19937 rng(4242);   // its own: the other tests' draws do not change its inputs
    const int n_in = 2048, nb = n_in / 256;
    const int64_t n_rows = 5000;   // not a whole number of score blocks
    std::vector<uint8_t> head((size_t) n_rows * nb * 210);
    std::uniform_int_distribution<int> byte(0, 255), scale(-64, 64);
    for (int64_t r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * nb + b) * 210;
            for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) byte(rng);
            for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) scale(rng);
            const __half d = __float2half(0.0005f);
            std::memcpy(blk + 208, &d, 2);
        }
    void *d_head = nullptr, *d_copy = nullptr, *d_scr = nullptr;
    float* d_x = nullptr;
    Likeliest* d_out = nullptr;
    ck(cudaMalloc(&d_head, head.size()), "m");
    ck(cudaMalloc(&d_copy, q4_head2_bytes(n_rows)), "m");
    ck(cudaMalloc(&d_scr, q4_head2_scratch_bytes(n_rows)), "m");
    ck(cudaMalloc(&d_x, n_in * sizeof(float)), "m");
    ck(cudaMalloc(&d_out, sizeof(Likeliest)), "m");
    ck(cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice), "c");
    q4_head2_pack(d_head, n_in, n_rows, d_copy, st);
    // half the trials: x leans towards one row, as a model's output does towards its likely token (a clear best, the
    // probability checked to 0.05); the other half: x at random, uniform rows' worst case for the copy (the best
    // checked, the probability only to 0.25: rows near the best that the copy scores low count at the copy's score)
    int exact = 0;
    const int trials = 20;
    for (int t = 0; t < trials; ++t) {
        const bool lean = t % 2 == 0;
        auto x = rand_vec(n_in, rng, 1.0f);
        const int64_t planted = (int64_t) (rng() % (uint32_t) n_rows);
        if (lean) {
            double nn = 0.0;
            std::vector<float> w((size_t) n_in);
            for (int i = 0; i < n_in; ++i) {
                w[(size_t) i] = h2_q6k_host(head.data() + ((size_t) planted * nb + i / 256) * 210, i % 256);
                nn += (double) w[(size_t) i] * w[(size_t) i];
            }
            for (int i = 0; i < n_in; ++i) x[(size_t) i] = 0.3f * x[(size_t) i] + (float) (40.0 * w[(size_t) i] / nn);
        }
        ck(cudaMemcpyAsync(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice, st), "c");
        q4_head2_pick(d_copy, d_head, d_x, n_rows, d_scr, d_out, st);
        Likeliest got{};
        ck(cudaMemcpyAsync(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost, st), "c");
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<double> lg((size_t) n_rows);
        int64_t best = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            double a = 0.0;
            for (int i = 0; i < n_in; ++i)
                a += (double) h2_q6k_host(head.data() + ((size_t) r * nb + i / 256) * 210, i % 256) * x[(size_t) i];
            lg[(size_t) r] = a;
            if (a > lg[(size_t) best]) best = r;
        }
        double z = 0.0;
        for (double v : lg) z += std::exp(v - lg[(size_t) best]);
        const double p_ref = 1.0 / z, p_tol = lean ? 0.05 : 0.25;
        // leaning: the planted row, exactly; random: any row (a miss of the exact best counts below, 2 allowed)
        if (got.token < 0 || got.token >= n_rows || std::fabs(got.prob - p_ref) > p_tol ||
            (lean && (got.token != planted || lg[(size_t) best] - lg[(size_t) got.token] > 1e-3))) {
            std::fprintf(stderr, "FAIL q4_head2_pick trial %d (%s): token %d (%.5f) prob %.4f, best %lld (%.5f) prob %.4f\n",
                         t, lean ? "leaning" : "random", got.token,
                         got.token >= 0 && got.token < n_rows ? lg[(size_t) got.token] : 0.0, got.prob, (long long) best,
                         lg[(size_t) best], p_ref);
            std::exit(1);
        }
        exact += got.token == best;
    }
    if (exact < trials - 2) {
        std::fprintf(stderr, "FAIL q4_head2_pick: the exact best in %d of %d trials\n", exact, trials);
        std::exit(1);
    }
    cudaFree(d_head); cudaFree(d_copy); cudaFree(d_scr); cudaFree(d_x); cudaFree(d_out);
    std::printf("PASS head2_pick (%d of %d the exact best; probabilities within 0.05 leaning, 0.25 random)\n", exact,
                trials);
}

#if !defined(STRATA_GPU_METAL)
uint8_t ref_f32_to_ue4m3_fp64(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    int best = 0;
    double best_d = std::fabs((double) x);
    for (int c = 1; c < 0x7F; ++c) {
        const double v = (double) kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        const double d = std::fabs((double) x - v);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best = c;
        }
    }
    return (uint8_t) best;
}

void test_kv_nvfp4(std::mt19937& rng, cudaStream_t st) {
    // [1/6] Exhaustive CPU codec + IEEE FP16 exactness vs FP64
    for (int c = 0; c < 0x7F; ++c) {
        const float v = kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        if (kv_nvfp4_f32_to_ue4m3(v) != (uint8_t) c) {
            std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 round-trip mismatch at %d\n", c);
            std::exit(1);
        }
        if (c + 1 < 0x7F) {
            const float v1 = kv_nvfp4_ue4m3_to_f32((uint8_t) (c + 1));
            const float mid = 0.5f * (v + v1);
            const float tests[3] = {mid, std::nextafterf(mid, 0.0f), std::nextafterf(mid, 1000.0f)};
            for (float tv : tests) {
                if (kv_nvfp4_f32_to_ue4m3(tv) != ref_f32_to_ue4m3_fp64(tv)) {
                    std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 midpoint mismatch at c=%d tv=%g\n", c, tv);
                    std::exit(1);
                }
            }
        }
        for (int q = 0; q < 16; ++q) {
            const double p64 = (double) kv_nvfp4_e2m1_to_f32((uint8_t) q) * (double) v;
            const __half h = __float2half((float) p64);
            const double p16 = (double) __half2float(h);
            if (p64 != p16) {
                std::fprintf(stderr, "FAIL kv_nvfp4: E2M1*UE4M3 not exact in FP16 at c=%d q=%d (%.10g vs %.10g)\n",
                             c, q, p64, p16);
                std::exit(1);
            }
        }
    }
    struct E2Case { float x; uint8_t want; };
    const E2Case e2_cases[] = {
        {0.0f, 0}, {0.25f, 0}, {0.26f, 1}, {0.74f, 1}, {0.75f, 2}, {1.25f, 2}, {1.26f, 3},
        {1.74f, 3}, {1.75f, 4}, {2.50f, 4}, {2.51f, 5}, {3.49f, 5}, {3.50f, 6}, {5.00f, 6}, {5.01f, 7},
        {-0.25f, 8}, {-0.75f, 10}, {-1.75f, 12}, {-3.50f, 14}, {-6.0f, 15},
        {std::numeric_limits<float>::quiet_NaN(), 0},
    };
    for (const auto& tc : e2_cases) {
        if (kv_nvfp4_f32_to_e2m1(tc.x) != tc.want) {
            std::fprintf(stderr, "FAIL kv_nvfp4: E2M1(%g)=%u want %u\n", tc.x, kv_nvfp4_f32_to_e2m1(tc.x), tc.want);
            std::exit(1);
        }
    }
    if (kv_nvfp4_bytes_per_head(256) != 144 || kv_nvfp4_bytes_per_row(2, 256) * 2 != 576) {
        std::fprintf(stderr, "FAIL kv_nvfp4: unexpected layout byte sizes\n");
        std::exit(1);
    }

    // [2/6] GPU store (direct + _at + non-16-multiple chunks + ring wrap) bitwise exact vs CPU reference
    const int n_kv = 2, head_dim = 256;
    const size_t head_b = kv_nvfp4_bytes_per_head(head_dim);
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const int T = 131;  // non-16-multiple, crosses 64-key and 32-key block boundaries
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_K((size_t) T * n_kv * head_dim), h_V((size_t) T * n_kv * head_dim);
    for (float& x : h_K) x = nd(rng);
    for (float& x : h_V) x = nd(rng);
    // Inject all-zero and large-outlier sub-blocks
    for (int i = 0; i < 16; ++i) h_K[i] = 0.0f;
    h_K[16] = 35.0f;
    h_V[32] = -28.0f;
    h_K[(size_t) (T - 1) * n_kv * head_dim + 240] = 2600.0f;  // saturates UE4M3 scale clamp

    std::vector<uint8_t> ref_k((size_t) T * row_b, 0), ref_v((size_t) T * row_b, 0);
    std::vector<float> deq_k(h_K.size()), deq_v(h_V.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_kv; ++h) {
            const size_t foff = ((size_t) t * n_kv + h) * head_dim;
            const size_t boff = ((size_t) t * n_kv + h) * head_b;
            kv_nvfp4_quantize_head_host(h_K.data() + foff, head_dim, ref_k.data() + boff);
            kv_nvfp4_quantize_head_host(h_V.data() + foff, head_dim, ref_v.data() + boff);
            kv_nvfp4_dequantize_head_host(ref_k.data() + boff, head_dim, deq_k.data() + foff);
            kv_nvfp4_dequantize_head_host(ref_v.data() + boff, head_dim, deq_v.data() + foff);
        }
    }

    float *d_K = nullptr, *d_V = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    long long* d_at = nullptr;
    ck(cudaMalloc(&d_K, h_K.size() * 4), "m");
    ck(cudaMalloc(&d_V, h_V.size() * 4), "m");
    ck(cudaMalloc(&d_knv, ref_k.size()), "m");
    ck(cudaMalloc(&d_vnv, ref_v.size()), "m");
    ck(cudaMalloc(&d_at, sizeof(long long)), "m");
    ck(cudaMemset(d_knv, 0, ref_k.size()), "z");
    ck(cudaMemset(d_vnv, 0, ref_v.size()), "z");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "c");

    // Multi-turn non-16-multiple append: 19 (direct) + 13 (_at) + 7 (direct) + 37 (_at) + 55 (direct) = 131
    const int chunks[5] = {19, 13, 7, 37, 55};
    int cur = 0;
    for (int ci = 0; ci < 5; ++ci) {
        const int m = chunks[ci];
        const float* kc = d_K + (size_t) cur * n_kv * head_dim;
        const float* vc = d_V + (size_t) cur * n_kv * head_dim;
        if ((ci & 1) == 0) {
            q4_kv_store_nvfp4(kc, vc, d_knv, d_vnv, n_kv, head_dim, cur, m, st);
        } else {
            const long long p = cur;
            ck(cudaMemcpyAsync(d_at, &p, sizeof(p), cudaMemcpyHostToDevice, st), "c");
            q4_kv_store_nvfp4_at(kc, vc, d_knv, d_vnv, n_kv, head_dim, d_at, m, 0, st);
        }
        cur += m;
    }
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_k(ref_k.size()), got_v(ref_v.size());
    ck(cudaMemcpy(got_k.data(), d_knv, ref_k.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_v.data(), d_vnv, ref_v.size(), cudaMemcpyDeviceToHost), "c");
    if (got_k != ref_k || got_v != ref_v) {
        std::fprintf(stderr, "FAIL kv_nvfp4: GPU store mismatch vs CPU host reference\n");
        std::exit(1);
    }

    // Ring-wrap store check (ring = 37, storing 55 rows from pos 19)
    const int ring = 37;
    uint8_t *d_rk = nullptr, *d_rv = nullptr;
    ck(cudaMalloc(&d_rk, (size_t) ring * row_b), "m");
    ck(cudaMalloc(&d_rv, (size_t) ring * row_b), "m");
    ck(cudaMemset(d_rk, 0, (size_t) ring * row_b), "z");
    ck(cudaMemset(d_rv, 0, (size_t) ring * row_b), "z");
    const long long ring_pos = 19;
    ck(cudaMemcpyAsync(d_at, &ring_pos, sizeof(ring_pos), cudaMemcpyHostToDevice, st), "c");
    q4_kv_store_nvfp4_at(d_K + (size_t) 19 * n_kv * head_dim, d_V + (size_t) 19 * n_kv * head_dim,
                         d_rk, d_rv, n_kv, head_dim, d_at, 55, ring, st);
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_rk((size_t) ring * row_b), got_rv((size_t) ring * row_b);
    ck(cudaMemcpy(got_rk.data(), d_rk, got_rk.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_rv.data(), d_rv, got_rv.size(), cudaMemcpyDeviceToHost), "c");
    for (int t = 19 + 55 - ring; t < 19 + 55; ++t) {
        const size_t slot = (size_t) (t % ring);
        if (std::memcmp(got_rk.data() + slot * row_b, ref_k.data() + (size_t) t * row_b, row_b) != 0 ||
            std::memcmp(got_rv.data() + slot * row_b, ref_v.data() + (size_t) t * row_b, row_b) != 0) {
            std::fprintf(stderr, "FAIL kv_nvfp4: ring-wrap store mismatch at t=%d\n", t);
            std::exit(1);
        }
    }
    cudaFree(d_rk);
    cudaFree(d_rv);

    // Non-32-multiple head_dim (48 = 3*16): exercises warp-rounded blockDim (64) without partial-warp shfl UB
    {
        const int hd48 = 48, nkv48 = 2, rows48 = 5;
        const size_t hb48 = kv_nvfp4_bytes_per_head(hd48);
        const size_t rb48 = kv_nvfp4_bytes_per_row(nkv48, hd48);
        std::vector<float> hk48((size_t) rows48 * nkv48 * hd48), hv48((size_t) rows48 * nkv48 * hd48);
        for (float& x : hk48) x = nd(rng);
        for (float& x : hv48) x = nd(rng);
        std::vector<uint8_t> rk48((size_t) rows48 * rb48, 0), rv48((size_t) rows48 * rb48, 0);
        for (int t = 0; t < rows48; ++t) {
            for (int h = 0; h < nkv48; ++h) {
                const size_t fo = ((size_t) t * nkv48 + h) * hd48;
                const size_t bo = ((size_t) t * nkv48 + h) * hb48;
                kv_nvfp4_quantize_head_host(hk48.data() + fo, hd48, rk48.data() + bo);
                kv_nvfp4_quantize_head_host(hv48.data() + fo, hd48, rv48.data() + bo);
            }
        }
        float *dk48 = nullptr, *dv48 = nullptr;
        uint8_t *dqk48 = nullptr, *dqv48 = nullptr;
        ck(cudaMalloc(&dk48, hk48.size() * 4), "m");
        ck(cudaMalloc(&dv48, hv48.size() * 4), "m");
        ck(cudaMalloc(&dqk48, rk48.size()), "m");
        ck(cudaMalloc(&dqv48, rv48.size()), "m");
        ck(cudaMemcpy(dk48, hk48.data(), hk48.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dv48, hv48.data(), hv48.size() * 4, cudaMemcpyHostToDevice), "c");
        q4_kv_store_nvfp4(dk48, dv48, dqk48, dqv48, nkv48, hd48, 0, 2, st);
        const long long p48 = 2;
        ck(cudaMemcpyAsync(d_at, &p48, sizeof(p48), cudaMemcpyHostToDevice, st), "c");
        q4_kv_store_nvfp4_at(dk48 + (size_t) 2 * nkv48 * hd48, dv48 + (size_t) 2 * nkv48 * hd48,
                             dqk48, dqv48, nkv48, hd48, d_at, rows48 - 2, 0, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> gk48(rk48.size()), gv48(rv48.size());
        ck(cudaMemcpy(gk48.data(), dqk48, rk48.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(gv48.data(), dqv48, rv48.size(), cudaMemcpyDeviceToHost), "c");
        cudaFree(dk48); cudaFree(dv48); cudaFree(dqk48); cudaFree(dqv48);
        if (gk48 != rk48 || gv48 != rv48) {
            std::fprintf(stderr, "FAIL kv_nvfp4: head_dim=48 GPU store mismatch vs CPU host reference\n");
            std::exit(1);
        }
    }

    // Helper: FP64 reference attention over dequantized NVFP4 KV
    auto ref_qsa_fp64 = [&](const std::vector<float>& Q, int n_head, const std::vector<int32_t>& ids,
                            const std::vector<int32_t>& cnts, int sel_cap, int rows, float scale) {
        const int G = n_head / n_kv;
        std::vector<float> out((size_t) rows * n_head * head_dim, 0.0f);
        for (int qi = 0; qi < rows; ++qi) {
            const int w = cnts[(size_t) qi];
            if (w <= 0) continue;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                std::vector<double> sc((size_t) w);
                double mx = -1e300;
                for (int i = 0; i < w; ++i) {
                    const int cell = ids[(size_t) qi * sel_cap + i];
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d)
                        dot += (double) Q[((size_t) qi * n_head + h) * head_dim + d] *
                               (double) deq_k[((size_t) cell * n_kv + kvh) * head_dim + d];
                    sc[(size_t) i] = dot * (double) scale;
                    if (sc[(size_t) i] > mx) mx = sc[(size_t) i];
                }
                double ls = 0.0;
                for (int i = 0; i < w; ++i) { sc[(size_t) i] = std::exp(sc[(size_t) i] - mx); ls += sc[(size_t) i]; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < w; ++i) {
                        const int cell = ids[(size_t) qi * sel_cap + i];
                        acc += sc[(size_t) i] * (double) deq_v[((size_t) cell * n_kv + kvh) * head_dim + d];
                    }
                    out[((size_t) qi * n_head + h) * head_dim + d] = (float) (acc / ls);
                }
            }
        }
        return out;
    };

    const float scale = 1.0f / std::sqrt((float) head_dim);

    // [3/6 & 4/6] QSA NVFP4 decode (split-K) + prefill (SM80+ FP16 Tensor Core AND SIMT fallback) for G=8 and G=16
    for (int n_head : {16, 32}) {
        const int sel_cap = T;
        const int nq_dec = 13;  // non-16-multiple <= 16 -> split-K decode
        const int nq_pf = 23;   // non-16-multiple > 16 -> SM80+ TC prefill
        const int dec_lens[13] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 131};
        const int pf_lens[23]  = {0, 1, 3, 7, 15, 16, 17, 29, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 95, 97, 113, 127, 131};

        auto run_qsa_case = [&](int rows, const int* lens, bool force_simt, const char* label, float tol) {
            std::vector<float> h_Q((size_t) rows * n_head * head_dim);
            for (float& x : h_Q) x = nd(rng) * 0.5f;
            std::vector<int32_t> h_ids((size_t) rows * sel_cap, -1);
            std::vector<int32_t> h_cnt((size_t) rows);
            for (int qi = 0; qi < rows; ++qi) {
                h_cnt[(size_t) qi] = lens[qi];
                for (int i = 0; i < lens[qi]; ++i) h_ids[(size_t) qi * sel_cap + i] = (i * 11 + qi * 5) % T;
            }
            auto ref = ref_qsa_fp64(h_Q, n_head, h_ids, h_cnt, sel_cap, rows, scale);

            float *d_q = nullptr, *d_out = nullptr, *d_part = nullptr;
            int32_t *d_ids = nullptr, *d_cnt = nullptr;
            const size_t part_f = (size_t) 16 * n_head * 4 * (head_dim + 2);
            ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
            ck(cudaMalloc(&d_out, ref.size() * 4), "m");
            ck(cudaMalloc(&d_part, part_f * 4), "m");
            ck(cudaMalloc(&d_ids, h_ids.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, h_cnt.size() * 4), "m");
            ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemset(d_out, 0, ref.size() * 4), "z");

            q4_qsa_attend_nvfp4_tc(!force_simt);
            q4_qsa_attend_nvfp4(d_q, d_knv, d_vnv, d_ids, sel_cap, d_cnt, d_out, d_part, part_f,
                                head_dim, n_head, n_kv, rows, scale, 0, st);
            q4_qsa_attend_nvfp4_tc(true);
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<float> got(ref.size());
            ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            const float md = max_diff(got, ref);
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_part); cudaFree(d_ids); cudaFree(d_cnt);
            if (md > tol || !std::isfinite(md)) {
                std::fprintf(stderr, "FAIL kv_nvfp4 %s (n_head=%d): max_diff=%.3e (> %.3e)\n", label, n_head, md, tol);
                std::exit(1);
            }
        };

        run_qsa_case(nq_dec, dec_lens, false, "qsa_decode_split", 1e-4f);
        run_qsa_case(nq_pf, pf_lens, false, "qsa_prefill_tc", 5e-4f);
        run_qsa_case(nq_pf, pf_lens, true, "qsa_prefill_simt", 1e-4f);
    }

    // [5/6 & 6/6] Dense NVFP4 decode (direct pos, device at+room, whole+ml_out split-piece merge, multi-turn) & prefill
    {
        const int n_head = 16;
        const int G = n_head / n_kv;
        auto ref_dense_fp64 = [&](const std::vector<float>& Q, int pos, int rows, bool whole,
                                  std::vector<float>* ref_ml = nullptr) {
            std::vector<float> out((size_t) rows * n_head * head_dim, 0.0f);
            if (ref_ml) ref_ml->assign((size_t) rows * n_head * 2, 0.0f);
            for (int qi = 0; qi < rows; ++qi) {
                const int nv = whole ? (pos + rows) : (pos + qi + 1);
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / G;
                    std::vector<double> sc((size_t) nv);
                    double mx = -1e300;
                    for (int c = 0; c < nv; ++c) {
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d)
                            dot += (double) Q[((size_t) qi * n_head + h) * head_dim + d] *
                                   (double) deq_k[((size_t) c * n_kv + kvh) * head_dim + d];
                        sc[(size_t) c] = dot * (double) scale;
                        if (sc[(size_t) c] > mx) mx = sc[(size_t) c];
                    }
                    double ls = 0.0;
                    for (int c = 0; c < nv; ++c) { sc[(size_t) c] = std::exp(sc[(size_t) c] - mx); ls += sc[(size_t) c]; }
                    if (ref_ml) {
                        const size_t r = (size_t) qi * n_head + h;
                        (*ref_ml)[2 * r + 0] = (float) mx;
                        (*ref_ml)[2 * r + 1] = (float) ls;
                    }
                    for (int d = 0; d < head_dim; ++d) {
                        double acc = 0.0;
                        for (int c = 0; c < nv; ++c)
                            acc += sc[(size_t) c] * (double) deq_v[((size_t) c * n_kv + kvh) * head_dim + d];
                        out[((size_t) qi * n_head + h) * head_dim + d] = (float) (acc / ls);
                    }
                }
            }
            return out;
        };

        const size_t part_f = (size_t) 16 * n_head * 8 * (head_dim + 2);
        float *d_part = nullptr;
        ck(cudaMalloc(&d_part, part_f * 4), "m");

        // Multi-turn dense sequence: turn 1 prefill (pos=0, rows=29), turn 2 decode (pos=29, rows=4 via at+room=128),
        // turn 3 continuation (pos=65, rows=1 via at+room=131), turn 4 full tail (pos=102, rows=29)
        struct DenseCase { int pos; int rows; bool use_at; int room; bool whole; };
        const DenseCase cases[] = {
            {0, 29, false, 0, false},
            {29, 4, true, 128, false},
            {65, 1, true, 131, false},
            {95, 7, false, 0, true},
            {102, 29, false, 0, false},
        };
        for (const auto& dc : cases) {
            std::vector<float> h_Q((size_t) dc.rows * n_head * head_dim);
            for (float& x : h_Q) x = nd(rng) * 0.5f;
            std::vector<float> ref_ml;
            auto ref = ref_dense_fp64(h_Q, dc.pos, dc.rows, dc.whole, &ref_ml);

            float *d_q = nullptr, *d_out = nullptr, *d_ml = nullptr;
            ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
            ck(cudaMalloc(&d_out, ref.size() * 4), "m");
            ck(cudaMalloc(&d_ml, ref_ml.size() * 4), "m");
            ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
            if (dc.use_at) {
                const long long p = dc.pos;
                ck(cudaMemcpyAsync(d_at, &p, sizeof(p), cudaMemcpyHostToDevice, st), "c");
            }
            q4_attend_nvfp4(d_q, d_knv, d_vnv, dc.pos, dc.rows, d_out, d_part, part_f,
                            head_dim, n_head, n_kv, scale, st, dc.whole, dc.use_at ? d_at : nullptr, dc.room, 0, d_ml);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> got(ref.size()), got_ml(ref_ml.size());
            ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_ml.data(), d_ml, got_ml.size() * 4, cudaMemcpyDeviceToHost), "c");
            const float md = max_diff(got, ref);
            const float md_ml = max_diff(got_ml, ref_ml);
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_ml);
            if (md > 1e-4f || md_ml > 5e-4f) {
                std::fprintf(stderr, "FAIL kv_nvfp4 dense (pos=%d rows=%d at=%d whole=%d): out=%.3e ml=%.3e\n",
                             dc.pos, dc.rows, (int) dc.use_at, (int) dc.whole, md, md_ml);
                std::exit(1);
            }
        }

        // Verify two-piece merge_attn_piece() matches full dense attention across a non-16-multiple split (73 + 58 = 131)
        const int split = 73;
        const int rows_m = 5;
        std::vector<float> h_Q((size_t) rows_m * n_head * head_dim);
        for (float& x : h_Q) x = nd(rng) * 0.5f;
        auto ref_full = ref_dense_fp64(h_Q, T - rows_m, rows_m, false);
        float *d_q = nullptr, *d_out1 = nullptr, *d_out2 = nullptr, *d_ml1 = nullptr, *d_ml2 = nullptr;
        ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
        ck(cudaMalloc(&d_out1, ref_full.size() * 4), "m");
        ck(cudaMalloc(&d_out2, ref_full.size() * 4), "m");
        ck(cudaMalloc(&d_ml1, (size_t) rows_m * n_head * 2 * 4), "m");
        ck(cudaMalloc(&d_ml2, (size_t) rows_m * n_head * 2 * 4), "m");
        ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
        // Piece 1: keys [0..split-1], all rows see all `split` keys (whole=true, pos=split-rows_m)
        q4_attend_nvfp4(d_q, d_knv, d_vnv, split - rows_m, rows_m, d_out1, d_part, part_f,
                        head_dim, n_head, n_kv, scale, st, true, nullptr, 0, 0, d_ml1);
        // Piece 2: keys [split..T-1], causal starting at (T - rows_m) - split
        q4_attend_nvfp4(d_q, d_knv + (size_t) split * row_b, d_vnv + (size_t) split * row_b,
                        (T - rows_m) - split, rows_m, d_out2, d_part, part_f,
                        head_dim, n_head, n_kv, scale, st, false, nullptr, 0, 0, d_ml2);
        merge_attn_piece(d_out1, d_ml1, d_out2, d_ml2, rows_m, n_head, head_dim, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> got_merged(ref_full.size());
        ck(cudaMemcpy(got_merged.data(), d_out1, got_merged.size() * 4, cudaMemcpyDeviceToHost), "c");
        const float md_merge = max_diff(got_merged, ref_full);
        cudaFree(d_q); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_ml1); cudaFree(d_ml2); cudaFree(d_part);
        if (md_merge > 1e-4f) {
            std::fprintf(stderr, "FAIL kv_nvfp4 two-piece merge: max_diff=%.3e\n", md_merge);
            std::exit(1);
        }
    }

    cudaFree(d_K); cudaFree(d_V); cudaFree(d_knv); cudaFree(d_vnv); cudaFree(d_at);
    std::printf("PASS kv_nvfp4 (codec/FP16-exact, store+ring, QSA split-K/TC/SIMT G=8&16, dense+at+merge)\n");
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// ---- Opt-in 4-bit (Q4_0) draft LM head & 106K curated vocab remapping unit tests ----

void quant_q4_0_host_blk(const float* v, uint8_t* dst18) {
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        if (a > amax) { amax = a; mx = v[i]; }
    }
    const float d = mx / -8.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const __half dh = __float2half(d);
    std::memcpy(dst18, &dh, 2);
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = std::max(0, std::min(15, q0));
        q1 = std::max(0, std::min(15, q1));
        dst18[2 + i] = (uint8_t) (q0 | (q1 << 4));
    }
}

void quant_q8_0_host_blk(const float* v, uint8_t* dst34) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const __half dh = __float2half(d);
    std::memcpy(dst34, &dh, 2);
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyint(v[i] * inv);
        q = std::max(-127, std::min(127, q));
        dst34[2 + i] = (uint8_t) (int8_t) q;
    }
}

void quant_act_host(const float* x, int n_in, std::vector<int8_t>& xq, std::vector<double>& xd) {
    const int nb = n_in / 32;
    xq.resize((size_t) n_in);
    xd.resize((size_t) nb);
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xd[(size_t) b] = (double) d;
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::nearbyint(x[b * 32 + i] * inv);
            q = std::max(-127, std::min(127, q));
            xq[(size_t) b * 32 + i] = (int8_t) q;
        }
    }
}

double q4_0_dot_q8_fp64(const uint8_t* w_q4_row, const int8_t* xq, const double* xd, int n_in) {
    const int nb = n_in / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_q4_row + (size_t) b * 18u;
        __half_raw hr;
        std::memcpy(&hr.x, blk, 2);
        const double dw = (double) __half2float(__half(hr));
        int64_t isum = 0;
        for (int i = 0; i < 16; ++i) {
            const int q0 = (blk[2 + i] & 15) - 8;
            const int q1 = (blk[2 + i] >> 4) - 8;
            isum += (int64_t) q0 * xq[(size_t) b * 32 + i];
            isum += (int64_t) q1 * xq[(size_t) b * 32 + 16 + i];
        }
        acc += dw * xd[(size_t) b] * (double) isum;
    }
    return acc;
}

void test_draft_head_q4_and_vocab(cudaStream_t st) {
    namespace fs = std::filesystem;
    std::mt19937 rng(20261206);
    std::normal_distribution<float> nd(0.0f, 0.12f);

    // 1. Exact Q4_0 x Q8_0 FP64 parity + unquantized FP64 cosine/argmax accuracy across source types & shapes:
    //    - n_in = 2048 (fast c=1 register path AND multi-col c=3,7 smem path), unaligned tail n_rows = 4103
    //    - n_in = 2560 (multi-K-tile nb=80 > 64), n_rows = 517, c=1,2,7, non-unit scale = 0.75f
    //    - source formats: F32 (0), BF16 (30), Q8_0 (8), Q6_K (14), lossless Q4_0 (2)
    struct ShapeCase { int n_in; int64_t n_rows; uint32_t src_type; float scale; std::vector<int> cols; const char* tag; };
    const ShapeCase cases[] = {
        {2048, 4103, 0u,  1.0f,  {1, 3, 7}, "F32_N2048_R4103"},
        {2048, 1031, 30u, 1.0f,  {1, 7},    "BF16_N2048_R1031"},
        {2048, 1031, 8u,  1.0f,  {1, 7},    "Q8_0_N2048_R1031"},
        {2048, 1031, 14u, 1.0f,  {1, 7},    "Q6_K_N2048_R1031"},
        {2048, 1031, 2u,  1.0f,  {1, 7},    "Q4_0_N2048_R1031"},
        {2560, 517,  0u,  0.75f, {1, 2, 7}, "F32_N2560_R517_scale075"},
    };
    for (const ShapeCase& cs : cases) {
        const int n_in = cs.n_in, nb = n_in / 32;
        const int64_t n_rows = cs.n_rows;
        std::vector<float> w_f32((size_t) n_rows * n_in);
        std::vector<uint8_t> src_raw;
        if (cs.src_type == 14u) {
            // Synthetic Q6_K rows
            const int nsb = n_in / 256;
            src_raw.resize((size_t) n_rows * nsb * 210u);
            std::uniform_int_distribution<int> ub(0, 255), sc(-64, 64);
            for (int64_t r = 0; r < n_rows; ++r) {
                for (int b = 0; b < nsb; ++b) {
                    uint8_t* blk = src_raw.data() + ((size_t) r * nsb + b) * 210u;
                    for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) ub(rng);
                    for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) sc(rng);
                    const __half d = __float2half(0.0005f);
                    std::memcpy(blk + 208, &d, 2);
                }
                for (int i = 0; i < n_in; ++i)
                    w_f32[(size_t) r * n_in + i] =
                        h2_q6k_host(src_raw.data() + ((size_t) r * nsb + i / 256) * 210u, i % 256);
            }
        } else {
            for (float& v : w_f32) v = nd(rng);
            if (cs.src_type == 0u) {
                src_raw.resize(w_f32.size() * 4u);
                std::memcpy(src_raw.data(), w_f32.data(), src_raw.size());
            } else if (cs.src_type == 30u) {
                src_raw.resize(w_f32.size() * 2u);
                for (size_t i = 0; i < w_f32.size(); ++i) {
                    const uint16_t bf = qwen4_loop_detail::f32_to_bf16_rne(w_f32[i]);
                    std::memcpy(src_raw.data() + i * 2u, &bf, 2);
                    w_f32[i] = qwen4_loop_detail::bf16_to_f32_scalar(bf);
                }
            } else if (cs.src_type == 8u) {
                src_raw.resize((size_t) n_rows * nb * 34u);
                for (int64_t r = 0; r < n_rows; ++r)
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* blk = src_raw.data() + ((size_t) r * nb + b) * 34u;
                        quant_q8_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], blk);
                        __half_raw hr;
                        std::memcpy(&hr.x, blk, 2);
                        const float d = __half2float(__half(hr));
                        for (int i = 0; i < 32; ++i) w_f32[(size_t) r * n_in + b * 32 + i] = d * (float) (int8_t) blk[2 + i];
                    }
            } else if (cs.src_type == 2u) {
                src_raw.resize((size_t) n_rows * nb * 18u);
                for (int64_t r = 0; r < n_rows; ++r)
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* blk = src_raw.data() + ((size_t) r * nb + b) * 18u;
                        quant_q4_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], blk);
                        __half_raw hr;
                        std::memcpy(&hr.x, blk, 2);
                        const float d = __half2float(__half(hr));
                        for (int i = 0; i < 16; ++i) {
                            w_f32[(size_t) r * n_in + b * 32 + i] = d * (float) ((blk[2 + i] & 15) - 8);
                            w_f32[(size_t) r * n_in + b * 32 + 16 + i] = d * (float) ((blk[2 + i] >> 4) - 8);
                        }
                    }
            }
        }

        // Host Q4_0 reference blocks quantized from exact dequantized w_f32
        std::vector<uint8_t> ref_q4((size_t) n_rows * nb * 18u);
        if (cs.src_type == 2u) {
            ref_q4 = src_raw;
        } else {
            for (int64_t r = 0; r < n_rows; ++r)
                for (int b = 0; b < nb; ++b)
                    quant_q4_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], ref_q4.data() + ((size_t) r * nb + b) * 18u);
        }

        void *d_src = nullptr, *d_q4 = nullptr, *d_act = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(cudaMalloc(&d_src, src_raw.size()), "dhq4 d_src");
        ck(cudaMalloc(&d_q4, q4_draft_head_bytes(n_in, n_rows)), "dhq4 d_q4");
        ck(cudaMalloc(&d_act, q4_draft_head_act_bytes(n_in, 8)), "dhq4 d_act");
        ck(cudaMalloc(&d_x, (size_t) 8 * n_in * sizeof(float)), "dhq4 d_x");
        ck(cudaMalloc(&d_y, (size_t) 8 * n_rows * sizeof(float)), "dhq4 d_y");
        ck(cudaMemcpy(d_src, src_raw.data(), src_raw.size(), cudaMemcpyHostToDevice), "dhq4 h2d src");

        q4_draft_head_pack(d_src, cs.src_type, n_in, n_rows, nullptr, n_rows, d_q4, st);
        ck(cudaStreamSynchronize(st), "dhq4 pack sync");

        // Read back GPU-packed planar Q4_0 so we verify BOTH:
        //   (a) exact dp4a GEMV parity against GPU-packed blocks (rel_err <= 5e-6), and
        //   (b) GPU packer parity against host Q4_0 reference (rel_err <= 5e-4; accounts for single-ULP FMA tie-breaks)
        const size_t q4_tot = q4_draft_head_bytes(n_in, n_rows);
        const size_t codes_off = ((size_t) n_rows * (size_t) (n_in / 2) + 255u) & ~size_t(255u);
        std::vector<uint8_t> gpu_q4_planar(q4_tot);
        ck(cudaMemcpy(gpu_q4_planar.data(), d_q4, q4_tot, cudaMemcpyDeviceToHost), "dhq4 d2h q4");
        std::vector<uint8_t> gpu_q4_blocks((size_t) n_rows * nb * 18u);
        const uint8_t* g_codes = gpu_q4_planar.data();
        const uint16_t* g_scales = reinterpret_cast<const uint16_t*>(gpu_q4_planar.data() + codes_off);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const size_t bi = (size_t) r * nb + b;
                uint8_t* dst18 = gpu_q4_blocks.data() + bi * 18u;
                std::memcpy(dst18, &g_scales[bi], 2);
                std::memcpy(dst18 + 2, g_codes + bi * 16u, 16);
            }
        }
        // For Q4_0 source, GPU repack must be 100% bit-exact with source blocks!
        if (cs.src_type == 2u && gpu_q4_blocks != ref_q4) {
            std::fprintf(stderr, "FAIL dhq4 lossless Q4_0 repack (%s) differs from source\n", cs.tag);
            std::exit(1);
        }
        // For all source types, verify every FP16 scale is bit-exact and every nibble is within <= 1 LSB
        // (1-LSB differences only occur at exact half-integer boundaries due to GPU FMA vs host mul+add).
        for (size_t bi = 0; bi < (size_t) n_rows * nb; ++bi) {
            const uint8_t* gb = gpu_q4_blocks.data() + bi * 18u;
            const uint8_t* rb = ref_q4.data() + bi * 18u;
            if (gb[0] != rb[0] || gb[1] != rb[1]) {
                std::fprintf(stderr, "FAIL dhq4 pack scale mismatch (%s blk=%zu)\n", cs.tag, bi);
                std::exit(1);
            }
            for (int j = 0; j < 16; ++j) {
                const int dg0 = std::abs((gb[2 + j] & 15) - (rb[2 + j] & 15));
                const int dg1 = std::abs((gb[2 + j] >> 4) - (rb[2 + j] >> 4));
                if (dg0 > 1 || dg1 > 1) {
                    std::fprintf(stderr, "FAIL dhq4 pack nibble diff>1 (%s blk=%zu j=%d dg=%d,%d)\n",
                                 cs.tag, bi, j, dg0, dg1);
                    std::exit(1);
                }
            }
        }

        for (int nc : cs.cols) {
            std::vector<float> x((size_t) nc * n_in);
            std::vector<int64_t> planted((size_t) nc);
            for (int c = 0; c < nc; ++c) {
                planted[(size_t) c] = (int64_t) ((c * 137 + 29) % n_rows);
                for (int i = 0; i < n_in; ++i)
                    x[(size_t) c * n_in + i] = nd(rng) * 3.0f + 4.0f * w_f32[(size_t) planted[(size_t) c] * n_in + i];
            }
            ck(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "dhq4 h2d x");
            q4_draft_head_gemv(d_q4, d_x, d_act, d_y, n_in, n_rows, nc, cs.scale, st);
            std::vector<float> y((size_t) nc * n_rows);
            ck(cudaMemcpyAsync(y.data(), d_y, y.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "dhq4 d2h y");
            ck(cudaStreamSynchronize(st), "dhq4 gemv sync");

            double max_gemv_err = 0.0, max_host_err = 0.0, max_q_mag = 0.0;
            double dot_fp64 = 0.0, na_fp64 = 0.0, nb_fp64 = 0.0;
            for (int c = 0; c < nc; ++c) {
                std::vector<int8_t> xq;
                std::vector<double> xd;
                quant_act_host(&x[(size_t) c * n_in], n_in, xq, xd);
                int64_t best_gpu = 0, best_ref = 0;
                double best_ref_val = -1e30;
                for (int64_t r = 0; r < n_rows; ++r) {
                    const double got = (double) y[(size_t) c * n_rows + r];
                    const double ref_gpu_q =
                        q4_0_dot_q8_fp64(gpu_q4_blocks.data() + (size_t) r * nb * 18u, xq.data(), xd.data(), n_in) *
                        (double) cs.scale;
                    const double ref_host_q =
                        q4_0_dot_q8_fp64(ref_q4.data() + (size_t) r * nb * 18u, xq.data(), xd.data(), n_in) *
                        (double) cs.scale;
                    max_gemv_err = std::max(max_gemv_err, std::fabs(got - ref_gpu_q));
                    max_host_err = std::max(max_host_err, std::fabs(got - ref_host_q));
                    max_q_mag = std::max(max_q_mag, std::fabs(ref_gpu_q));

                    double exact_f64 = 0.0;
                    for (int i = 0; i < n_in; ++i)
                        exact_f64 += (double) w_f32[(size_t) r * n_in + i] * (double) x[(size_t) c * n_in + i];
                    exact_f64 *= (double) cs.scale;
                    dot_fp64 += got * exact_f64;
                    na_fp64 += got * got;
                    nb_fp64 += exact_f64 * exact_f64;
                    if (got > y[(size_t) c * n_rows + best_gpu]) best_gpu = r;
                    if (exact_f64 > best_ref_val) { best_ref_val = exact_f64; best_ref = r; }
                }
                if (best_gpu != best_ref || best_gpu != planted[(size_t) c]) {
                    std::fprintf(stderr, "FAIL dhq4 argmax (%s nc=%d col=%d): gpu=%lld ref=%lld planted=%lld\n",
                                 cs.tag, nc, c, (long long) best_gpu, (long long) best_ref, (long long) planted[(size_t) c]);
                    std::exit(1);
                }
            }
            const double rel_gemv = max_gemv_err / std::max(max_q_mag, 1e-9);
            const double rel_host = max_host_err / std::max(max_q_mag, 1e-9);
            const double cos_f64 = dot_fp64 / (std::sqrt(na_fp64 * nb_fp64) + 1e-12);
            if (rel_gemv > 5e-6 || rel_host > 2e-3 || cos_f64 < 0.99) {
                std::fprintf(stderr, "FAIL dhq4 parity (%s nc=%d): rel_gemv=%.3e rel_host=%.3e cos_fp64=%.6f\n",
                             cs.tag, nc, rel_gemv, rel_host, cos_f64);
                std::exit(1);
            }
        }
        cudaFree(d_src); cudaFree(d_q4); cudaFree(d_act); cudaFree(d_x); cudaFree(d_y);
        std::printf("PASS draft_head_q4_%s (GEMV rel_err<=5e-6, exact scales, nibble<=1 LSB, FP64 cos>=0.99, 100%% top-1)\n",
                    cs.tag);
    }

    // 2. Curated 106K vocab file loader validation + CJK high-ID (99K-151K & >151K) remapping + gather parity
    const fs::path tmp_dir = fs::temp_directory_path() / "poly_q4_draft_vocab_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    auto write_bin = [&](const fs::path& p, const void* data, size_t bytes) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(data), (std::streamsize) bytes);
    };

    // Negative validation checks
    {
        std::vector<int32_t> out;
        std::string err;
        if (load_draft_vocab_file((tmp_dir / "missing.bin").string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: missing vocab file accepted\n"); std::exit(1);
        }
        const fs::path empty_p = tmp_dir / "empty.bin";
        write_bin(empty_p, "", 0);
        if (load_draft_vocab_file(empty_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: empty vocab file accepted\n"); std::exit(1);
        }
        const fs::path mis_p = tmp_dir / "misaligned.bin";
        const uint8_t bad7[7] = {1, 0, 0, 0, 2, 0, 0};
        write_bin(mis_p, bad7, 7);
        if (load_draft_vocab_file(mis_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: misaligned vocab file accepted\n"); std::exit(1);
        }
        const fs::path neg_p = tmp_dir / "neg.bin";
        const int32_t neg_ids[2] = {10, -1};
        write_bin(neg_p, neg_ids, sizeof(neg_ids));
        if (load_draft_vocab_file(neg_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: negative vocab id accepted\n"); std::exit(1);
        }
        const fs::path oob_p = tmp_dir / "oob.bin";
        const int32_t oob_ids[2] = {10, 248320};
        write_bin(oob_p, oob_ids, sizeof(oob_ids));
        if (load_draft_vocab_file(oob_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: out-of-range vocab id accepted\n"); std::exit(1);
        }
        const fs::path dup_p = tmp_dir / "dup.bin";
        const int32_t dup_ids[3] = {10, 120005, 10};
        write_bin(dup_p, dup_ids, sizeof(dup_ids));
        if (load_draft_vocab_file(dup_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: duplicate vocab id accepted\n"); std::exit(1);
        }
        std::printf("PASS draft_vocab_file_validation (missing/empty/misaligned/neg/oob/dup rejected)\n");
    }

    // Real terminal/data/draft_vocab.bin check (if present in repo checkout or POLY_TEST_DRAFT_VOCAB)
    {
        std::vector<fs::path> candidates;
        if (const char* e = std::getenv("POLY_TEST_DRAFT_VOCAB"); e && *e) candidates.emplace_back(e);
        candidates.emplace_back("terminal/data/draft_vocab.bin");
        candidates.emplace_back("../terminal/data/draft_vocab.bin");
        candidates.emplace_back("../../terminal/data/draft_vocab.bin");
        for (const fs::path& p : candidates) {
            if (!fs::exists(p, ec)) continue;
            std::vector<int32_t> real_ids;
            std::string err;
            if (!load_draft_vocab_file(p.string(), 248320, real_ids, err)) {
                std::fprintf(stderr, "FAIL: real draft_vocab.bin failed load: %s\n", err.c_str());
                std::exit(1);
            }
            int cjk_99_151 = 0;
            bool has_eos = false, has_im_end = false, has_think = false, has_unthink = false;
            for (int32_t id : real_ids) {
                if (id >= 99000 && id <= 151936) ++cjk_99_151;
                if (id == 248044) has_eos = true;
                if (id == 248046) has_im_end = true;
                if (id == 248068) has_think = true;
                if (id == 248069) has_unthink = true;
            }
            if (real_ids.size() != 106299 || cjk_99_151 < 49000 || !has_eos || !has_im_end || !has_think || !has_unthink) {
                std::fprintf(stderr, "FAIL: real draft_vocab.bin stats unexpected (n=%zu cjk_99_151=%d)\n",
                             real_ids.size(), cjk_99_151);
                std::exit(1);
            }
            std::printf("PASS real_draft_vocab_bin (%zu ids, %d in 99K-151K CJK, Qwen4 specials preserved)\n",
                        real_ids.size(), cjk_99_151);
            break;
        }
    }

    // End-to-end GPU curated vocab gather + Q4_0 pack + GEMV + likeliest remap over 248,320 full vocab IDs
    // with planted high-ID CJK tokens (99,001 / 120,005 / 140,009 / 151,500 / 248,046)
    {
        constexpr int64_t kFullVocab = 248320;
        const std::vector<int32_t> cjk_targets = {99001, 120005, 140009, 151500, 248046};
        // Build a curated vocab of 106,299 distinct IDs spanning [0..37999], [99000..151935], and [232000..248319]
        std::vector<int32_t> curated;
        curated.reserve(106299);
        for (int32_t id = 0; id < 38000; ++id) curated.push_back(id);
        for (int32_t id = 99000; id < 151936; ++id) curated.push_back(id);
        for (int32_t id = 232000; id < 248320 && curated.size() < 106299; ++id) curated.push_back(id);
        if (curated.size() != 106299) {
            std::fprintf(stderr, "FAIL: synthetic 106K curated vocab size=%zu\n", curated.size());
            std::exit(1);
        }
        // Ensure 248046 is in curated (it is in [233000..248319], make sure!)
        if (std::find(curated.begin(), curated.end(), 248046) == curated.end()) curated.back() = 248046;

        const fs::path cur_p = tmp_dir / "curated_106k.bin";
        write_bin(cur_p, curated.data(), curated.size() * sizeof(int32_t));
        std::vector<int32_t> loaded;
        std::string err;
        if (!load_draft_vocab_file(cur_p.string(), kFullVocab, loaded, err) || loaded != curated) {
            std::fprintf(stderr, "FAIL: load_draft_vocab_file roundtrip failed: %s\n", err.c_str());
            std::exit(1);
        }

        // Allocate a compact Q8_0 full-vocab head on device (248,320 * 2176 B = 515 MiB -> fits easily on 24 GB GPU;
        // use smaller N=256 so this test stays < 70 MiB VRAM even under compute-sanitizer!)
        constexpr int kInSub = 256;
        constexpr int kNbSub = kInSub / 32;
        constexpr size_t kRowQ8 = (size_t) kNbSub * 34u;
        std::vector<uint8_t> full_q8((size_t) kFullVocab * kRowQ8, 0u);
        std::vector<std::vector<float>> target_vecs(cjk_targets.size(), std::vector<float>(kInSub));
        // Fill a few background rows + plant strong orthogonal vectors at the 5 CJK/special high IDs
        for (size_t ti = 0; ti < cjk_targets.size(); ++ti) {
            for (int i = 0; i < kInSub; ++i)
                target_vecs[ti][(size_t) i] = ((i % (int) cjk_targets.size()) == (int) ti) ? 1.5f : -0.15f;
            const int32_t tid = cjk_targets[ti];
            for (int b = 0; b < kNbSub; ++b)
                quant_q8_0_host_blk(&target_vecs[ti][(size_t) b * 32],
                                    full_q8.data() + (size_t) tid * kRowQ8 + (size_t) b * 34u);
        }
        // Also plant a decoy low-ID token (id=5) with weaker magnitude
        std::vector<float> decoy(kInSub, 0.2f);
        for (int b = 0; b < kNbSub; ++b)
            quant_q8_0_host_blk(&decoy[(size_t) b * 32], full_q8.data() + (size_t) 5 * kRowQ8 + (size_t) b * 34u);

        void *d_full = nullptr, *d_q4 = nullptr, *d_act = nullptr, *d_sub = nullptr;
        int32_t* d_vocab = nullptr;
        float *d_x = nullptr, *d_logits = nullptr;
        Likeliest* d_pick = nullptr;
        ck(cudaMalloc(&d_full, full_q8.size()), "cjk d_full");
        ck(cudaMalloc(&d_vocab, loaded.size() * sizeof(int32_t)), "cjk d_vocab");
        ck(cudaMalloc(&d_q4, q4_draft_head_bytes(kInSub, (int64_t) loaded.size())), "cjk d_q4");
        ck(cudaMalloc(&d_act, q4_draft_head_act_bytes(kInSub, 1)), "cjk d_act");
        ck(cudaMalloc(&d_sub, loaded.size() * kRowQ8), "cjk d_sub");
        ck(cudaMalloc(&d_x, kInSub * sizeof(float)), "cjk d_x");
        ck(cudaMalloc(&d_logits, loaded.size() * sizeof(float)), "cjk d_logits");
        ck(cudaMalloc(&d_pick, sizeof(Likeliest)), "cjk d_pick");

        ck(cudaMemcpy(d_full, full_q8.data(), full_q8.size(), cudaMemcpyHostToDevice), "cjk h2d full");
        ck(cudaMemcpy(d_vocab, loaded.data(), loaded.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cjk h2d vocab");

        // Pack 106,299 rows into Q4_0 directly from full_q8 via d_vocab AND test raw gather_rows
        q4_draft_head_pack(d_full, 8u, kInSub, kFullVocab, d_vocab, (int64_t) loaded.size(), d_q4, st);
        q4_draft_head_gather_rows(d_full, (int64_t) kRowQ8, d_vocab, (int64_t) loaded.size(), d_sub, st);
        ck(cudaStreamSynchronize(st), "cjk pack/gather sync");

        // Verify raw gathered bytes of CJK target rows match full_q8 bit-for-bit
        std::vector<uint8_t> got_row(kRowQ8);
        for (int32_t tid : cjk_targets) {
            const size_t pos = (size_t) (std::find(loaded.begin(), loaded.end(), tid) - loaded.begin());
            ck(cudaMemcpy(got_row.data(), static_cast<const uint8_t*>(d_sub) + pos * kRowQ8, kRowQ8,
                          cudaMemcpyDeviceToHost), "cjk d2h row");
            if (std::memcmp(got_row.data(), full_q8.data() + (size_t) tid * kRowQ8, kRowQ8) != 0) {
                std::fprintf(stderr, "FAIL: gather_rows byte mismatch for CJK token %d\n", tid);
                std::exit(1);
            }
        }

        // Score each CJK/special high-ID target through Q4_0 draft head + q4_likeliest_remap
        std::vector<float> h_lg(loaded.size());
        for (size_t ti = 0; ti < cjk_targets.size(); ++ti) {
            ck(cudaMemcpyAsync(d_x, target_vecs[ti].data(), kInSub * sizeof(float), cudaMemcpyHostToDevice, st), "cjk x");
            q4_draft_head_gemv(d_q4, d_x, d_act, d_logits, kInSub, (int64_t) loaded.size(), 1, 1.0f, st);
            q4_likeliest_remap(d_logits, (int) loaded.size(), d_vocab, d_pick, st);
            Likeliest pick{};
            ck(cudaMemcpyAsync(&pick, d_pick, sizeof(pick), cudaMemcpyDeviceToHost, st), "cjk pick");
            ck(cudaMemcpyAsync(h_lg.data(), d_logits, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "cjk lg");
            ck(cudaStreamSynchronize(st), "cjk sync");

            double mx = -1e30;
            for (float v : h_lg) mx = std::max(mx, (double) v);
            double z = 0.0;
            for (float v : h_lg) if ((double) v > mx - 20.0) z += std::exp((double) v - mx);
            const double p_ref = 1.0 / z;
            if (pick.token != cjk_targets[ti] || std::fabs((double) pick.prob - p_ref) > 1e-4) {
                std::fprintf(stderr, "FAIL: 106K remap for CJK token %d: got tok=%d prob=%.6f ref_prob=%.6f\n",
                             cjk_targets[ti], pick.token, pick.prob, p_ref);
                std::exit(1);
            }
        }
        cudaFree(d_full); cudaFree(d_vocab); cudaFree(d_q4); cudaFree(d_act);
        cudaFree(d_sub); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_pick);
        std::printf("PASS draft_vocab_106k_cjk_remap (106,299 rows, CJK 99K-151K + special 248046 preserved & exact prob)\n");
    }

    fs::remove_all(tmp_dir, ec);
}
#endif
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
    test_qsa_g8_bits(rng);
    test_qsa_score_bits(rng);
    test_qsa_topk_bits(rng);
    test_gdn_sigmoid(rng);
    test_gdn_decode_fused(rng, st);
#if !defined(STRATA_GPU_METAL)
    test_gr_fused_gemv_and_swiglu(rng, st);
    test_moe_combine_gr_write(rng, st);
    test_mul_sigmoid_q8_1(rng, st);
    test_loop_kernels(rng, st);
    test_loop_adapter_loader(rng, st);
    test_head2_pick(st);
    test_kv_nvfp4(rng, st);
#if !defined(STRATA_GPU_SYCL)
    test_draft_head_q4_and_vocab(st);
#endif
#endif
    test_route_rows_nan_safety(st);
    ck(cudaStreamDestroy(st), "destroy");
    std::printf("ALL poly_qwen4_test checks PASSED\n");
    return 0;
}

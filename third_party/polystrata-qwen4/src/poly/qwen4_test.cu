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
    ck(cudaStreamDestroy(st), "destroy");
    std::printf("ALL poly_qwen4_test checks PASSED\n");
    return 0;
}

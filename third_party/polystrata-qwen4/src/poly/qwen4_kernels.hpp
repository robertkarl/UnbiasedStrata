// src/poly/qwen4_kernels.hpp - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build the same sources.
// Every decode kernel reads positions from `at` on the device when given so layers stay CUDA Graph capturable.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// ---- 1. Fused Gated Residual (Hyper-Connection, arbitrary n_embd, hc, hc_lr) ----

/// Per-stream RMSNorm over [rows, hc, n_embd] with weights w_norm [hc * n_embd].
/// When xq != nullptr (requires n_embd % 32 == 0), also quantizes xn to Q8_1 blocks in the same launch.
void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream);

/// Residual scatter write in place on r [rows, hc * n_embd]:
///   r[t, c, d] += block_out[t, d] * (2.0f * sigmoid(inject[t, c] / hc)).
void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream);

/// Fused residual write of the previous sub-layer + per-stream RMSNorm of the next sub-layer + optional Q8_1 quant.
/// Updates r in place, writes xn [rows, hc * n_embd], and (when xq != nullptr) Q8_1 blocks of xn into xq.
void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream);

/// Splits merged down+inject projection output [rows, hc_lr + hc] into:
///   lo[t, k]     = silu(in[t, k] / hc),   k in [0, hc_lr)
///   inject[t, c] = in[t, hc_lr + c],      c in [0, hc)
/// When lo_xq != nullptr (requires hc_lr % 32 == 0), also quantizes lo to Q8_1 blocks in the same launch.
void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream);

/// In-place silu(lo / hc) over [rows, hc_lr], with optional fused Q8_1 quantization into lo_xq.
void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream);

/// Gated stream mean over [rows, hc, n_embd]:
///   mixed[t, d] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]).
/// When mixed_xq != nullptr (requires n_embd % 32 == 0), also quantizes mixed to Q8_1 blocks in the same launch.
void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream);

// ---- 2. PLE N-gram Engram (blk.1) ----

/// Fused PLE gating and pre-conv normalization over [rows, hc, n_embd]:
///   1) grouped RMSNorm on ple_k (w_norm_key) and hidden r (w_norm_query)
///   2) per-stream dot s = dot(k, q) / sqrt(n_embd), gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
///   3) gated[t, c, d] = ple_v[t, d] * gate[t, c]
///   4) conv_in = grouped RMSNorm(gated, w_norm_conv)
void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Dilated causal depthwise conv1d (kernel=conv_k, dilation=dil, hist=(conv_k-1)*dil) + SiLU + residual add:
///   hidden += gated + silu(conv1d(conv_in, hist, w_conv)),
/// and advances hist [D, hist_len] (oldest-first per channel). Supports window snapshots via snap / stride / snaps.
void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);

/// Multi-sequence variant of q4_ple_conv_res for Engine::step().
void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream);

// ---- 3. QSA Indexer & Sparse GQA Attention ----

/// Stores raw indexer keys [rows, idx_dim] into the 32-row ring idx_raw_ring [32, idx_dim], and for every position
/// completing a block of idx_block tokens computes:
///   pooled[b] = IMRoPE(RMSNorm(mean(raw[4b..4b+3]), w_k_norm, eps), first_member_pos).
/// When `at` is non-null, reads {pos, turn} from device `at` (CUDA Graph capturable).
/// When `block_axes` is non-null (image prompts), uses block_axes[t*3 + axis] for token t completing a block.
void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at = nullptr, const int32_t* block_axes = nullptr);

/// Multi-sequence variant of q4_idx_store_pool for Engine::step() (up to 32 rows across sequences).
struct Q4IdxSeqs {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};
void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream);

/// Scores complete pooled blocks b in [0, max_blocks) for `rows` queries idx_q [rows, idx_heads, idx_dim]:
///   score[t, b] = (b < (p+1)/idx_block) ? (1/sqrt(idx_dim)) * sum_h relu(dot(idx_q[t, h], idx_pool[b])) : -inf.
void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Exact radix top-k selection of top_blocks complete blocks (ascending block index tie-breaking, emitted in
/// ascending order) + incomplete tail positions (p+1)%idx_block -> sel_ids [rows, sel_cap] and sel_count [rows].
/// When (p+1)/idx_block <= top_blocks, emits 0..p directly.
void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                 const long long* at = nullptr);

/// Sparse GQA attention over sel_ids [rows, sel_cap] (sel_count [rows] valid cells per token).
/// Supports FP16 caches (keys/vals) or Q8_0 caches (kq8/vq8 with codes != nullptr; also used by Q4_0 via Q8 unpack).
/// Uses split-K chunked decode + merge when rows <= 16 and part_buf fits, else single-pass batched online softmax.
/// `ring` > 0 indexes cache rows modulo `ring` (for resident ring caches when all selected cells lie in VRAM).
void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

// ---- 4. MTP (blk.40) Input Fusion ----

/// Builds eh_proj input [rows * hc, 2 * n_embd] from token embeddings e [rows, n_embd] and trunk residual
/// h [rows, hc * n_embd]: row (t * hc + c) = [rms_norm(e[t], w_enorm) | rms_norm(h[t, c], w_hnorm[c])].
void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Splits a row-major [rows, na + nb] matrix into contiguous [rows, na] (out_a) and [rows, nb] (out_b).
void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream);

// ---- 5. Fused GDN Decode (conv4+SiLU+L2+gates, register state update, strided sigmoid output+Q8_1) ----

/// Fused Qwen4 GDN decode path for merged qkv_gate [rows, conv_dim + d_inner] and beta_alpha [rows, 2 * v_heads]:
/// replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + Q8_1 quant (8 launches -> 3).
/// When out_xq != nullptr (requires d_inner % 32 == 0), writes Q8_1 blocks of `out` into out_xq for B.wo.
void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past = nullptr, float* snap_state = nullptr,
                         size_t stride = 0, unsigned snaps = 0);

#if defined(STRATA_GPU_METAL)
/// Fused shared-expert scalar gate + in-place scale: for each row t in [0, rows), computes
/// s = sigmoid(dot(w_gate, xn[t])) and scales fo[t, :] *= s in one launch.
void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream);

/// Fused GR up-projection + sigmoid gate + hc-stream mean + optional Q8_1 quantization on Metal:
/// replaces lin(w_up, gr_lo, gr_gate, rows, q_up) + q4_gr_gate_mean_quant(gr_xn, gr_gate, out, out_xq, ...).
/// Supported for hc == 4, hc_lr == 256, rows in 1..8, n_embd % 32 == 0, w_type in {Q6_K (14), Q8_0 (8), Q4_K (12)}.
/// Returns true if launched, false to fall back to separate lin + q4_gr_gate_mean_quant.
bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);
#endif

}  // namespace strata::poly

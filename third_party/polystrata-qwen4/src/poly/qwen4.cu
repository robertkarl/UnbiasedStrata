// src/poly/qwen4.cu - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build identically.
#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid_div(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    const float tot = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {  // GGUF Q8_0 block (34 bytes, 2-byte aligned)
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {  // GGUF Q6_K block (210 bytes, 2-byte aligned)
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

__device__ __forceinline__ int load_int_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
}

// For 4 packed unsigned 6-bit values in [0, 63], returns 4 packed signed int8 values (v - 32).
// Pure bitwise, 0 borrows, identical on CUDA and HIP, bit-exact with __vsubss4(x, 0x20202020).
__device__ __forceinline__ int sub32_u6x4(int x) {
    const uint32_t u = (uint32_t) x ^ 0x20202020u;
    return (int) (u | ((u & 0x20202020u) * 6u));
}

// Quantizes 32 consecutive values held by a full warp into one Q8_1 block.
__device__ __forceinline__ void q8_put(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    if (!snap || !(snaps & (1u << row))) return nullptr;
    return snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_norm_kernel(float* r, const float* block_out,
                  const float* prev_inject, const float* __restrict__ w_norm,
                  float* xn, QB* xq,
                  int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn + row_off;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * hc + c] / float(hc));
        bo = block_out + (size_t) t * n_embd;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        // Cache each thread's up-to-8 elements in registers (eliminates the second DRAM read of r_row).
        float cached[8];
        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = fmaf(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
        QB* q_base = nullptr;
        if constexpr (QUANT) {
            q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
        }
        k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            const float xi = cached[k] * inv * __ldg(wn + i);
            xn_row[i] = xi;
            if constexpr (QUANT) q8_put(q_base, i, xi);
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss / float(n_embd) + eps);

    QB* q_base = nullptr;
    if constexpr (QUANT) {
        q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
    }
    for (int i = tid; i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * __ldg(wn + i);
        xn_row[i] = xi;
        if constexpr (QUANT) q8_put(q_base, i, xi);
    }
}

__global__ void __launch_bounds__(256)
q4_gr_write_kernel(float* r, const float* block_out,
                   const float* inject, int n_embd, int hc) {
    pdl_trigger();
    pdl_wait();
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * hc + c] / float(hc));
    float* r_row = r + ((size_t) t * hc + c) * n_embd;
    const float* bo = block_out + (size_t) t * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += 256) {
        r_row[i] = fmaf(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_silu_kernel(const float* __restrict__ in, float* __restrict__ lo, QB* __restrict__ lo_xq,
                  float* __restrict__ inject, int hc_lr, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    const float* src = SPLIT ? (in + (size_t) t * (hc_lr + hc)) : (lo + (size_t) t * hc_lr);
    float* dst = lo + (size_t) t * hc_lr;
    QB* q_dst = QUANT ? (lo_xq + (size_t) t * (hc_lr >> 5)) : nullptr;

    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) {
            inject[(size_t) t * hc + tid] = src[hc_lr + tid];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sigmoid(v);
            dst[k] = y;
            if constexpr (QUANT) q8_put(q_dst, k, y);
        }
    }
}

template <bool QUANT, int HC_FIXED = 0>
__global__ void __launch_bounds__(256)
q4_gr_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                       float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                       int n_embd, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H = HC_FIXED > 0 ? HC_FIXED : hc;
    const float inv_hc = 1.0f / float(H);
    const size_t base = (size_t) t * H * n_embd;
    float* out = mixed + (size_t) t * n_embd;
    QB* q_out = QUANT ? (mixed_xq + (size_t) t * (n_embd >> 5)) : nullptr;

    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
        if constexpr (HC_FIXED > 0) {
#pragma unroll
            for (int c = 0; c < HC_FIXED; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        } else {
            for (int c = 0; c < H; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if constexpr (QUANT) q8_put(q_out, d, y);
    }
}

// ---- 2. PLE N-gram Engram Kernels ----

__global__ void __launch_bounds__(256)
q4_ple_gate_norm_kernel(const float* __restrict__ ple_k, const float* __restrict__ ple_v,
                        const float* __restrict__ hidden,
                        const float* __restrict__ w_nk, const float* __restrict__ w_nq,
                        const float* __restrict__ w_nc,
                        float* __restrict__ gated, float* __restrict__ conv_in,
                        int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    const float* kr = ple_k + row_off;
    const float* hr = hidden + row_off;
    const float* vr = ple_v + (size_t) t * n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(hv, hv, ssq);
    }
    const float inv_k = rsqrtf(block_sum_256(ssk, part) / float(n_embd) + eps);
    const float inv_q = rsqrtf(block_sum_256(ssq, part) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[w_off + d];
        const float qn = hr[d] * inv_q * w_nq[w_off + d];
        dot = fmaf(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part) / sqrtf(float(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[row_off + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    const float inv_g = rsqrtf(block_sum_256(ssg, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        conv_in[row_off + d] = gated[row_off + d] * inv_g * w_nc[w_off + d];
    }
}

__device__ __forceinline__ void ple_conv_res_body(const float* __restrict__ conv_in, const float* __restrict__ gated,
                                                  const float* __restrict__ w_conv, float* __restrict__ hist,
                                                  float* __restrict__ hidden, int channels, int conv_k, int dil,
                                                  int rows, float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;   // 9 for conv_k=4, dil=3
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fmaf(h[k * dil], wc[k], sum);
        }
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (float* sp = snap_of(snap, stride, snaps, t)) {
            float* dst = sp + (size_t) c * hlen;
            for (int r = 0; r < hlen; ++r) dst[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                       const float* __restrict__ w_conv, float* __restrict__ hist,
                       float* __restrict__ hidden, int channels, int conv_k, int dil, int rows,
                       float* __restrict__ snap, size_t stride, unsigned snaps) {
    ple_conv_res_body(conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps);
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_seqs_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                            const float* __restrict__ w_conv, const SeqStates seqs,
                            float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int k = blockIdx.y;
    const size_t off = (size_t) seqs.first[k] * channels;
    ple_conv_res_body(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                      channels, conv_k, dil, seqs.rows[k], seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u);
}

// Parallel prefill variant (rows >= 32, no snapshots): 2D grid (grid(channels, 256), rows).
__global__ void __launch_bounds__(256)
q4_ple_conv_res_batch_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                             const float* __restrict__ w_conv, const float* __restrict__ hist,
                             float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const int hlen = (conv_k - 1) * dil;
    const float* wc = w_conv + (size_t) c * conv_k;
    const float* hc_ptr = hist + (size_t) c * hlen;
    float sum = 0.0f;
    for (int k = 0; k < conv_k; ++k) {
        const int p = t - (conv_k - 1 - k) * dil;
        const float x = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[hlen + p];
        sum = fmaf(x, wc[k], sum);
    }
    const size_t idx = (size_t) t * channels + c;
    const float act = sum * q4_sigmoid(sum);
    hidden[idx] += gated[idx] + act;
}

__global__ void __launch_bounds__(256)
q4_ple_hist_update_kernel(const float* __restrict__ conv_in, float* __restrict__ hist,
                          int channels, int hlen, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) {
        const int p = rows - hlen + r;
        h[r] = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[rows + r];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// ---- 3. QSA Indexer & Sparse GQA Attention Kernels ----

__device__ __forceinline__ void pool_and_rope_block(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, float* __restrict__ dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

// Small batch (rows <= kIdxRawRing - idx_block): pools completed blocks and writes raw keys to ring in one race-free launch.
__global__ void q4_idx_store_pool_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
        pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, ax, eps, s_vec, s_part);
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

// Large batch (rows > 12): step 1 pools completed blocks without writing ring; step 2 saves tail to ring.
__global__ void q4_idx_pool_only_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, pos, turn_first, ax, eps, s_vec, s_part);
}

__global__ void q4_idx_save_tail_kernel(
        const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
        int idx_dim, int idx_block, long long pos, int rows) {
    const int d = threadIdx.x;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = pos + t;
        idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
    }
}

__global__ void q4_idx_store_pool_seqs_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const Q4IdxSeqs seqs, const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = seqs.raw_ring[r];
    // A sequence in step() has 1 row, or 2 consecutive rows (r-1 and r) with --batch-mtp.
    const bool prev_same = (r > 0 && seqs.raw_ring[r - 1] == ring);
    const long long p0 = prev_same ? at[2 * (r - 1)] : p;
    const float* raw_cur = idx_kraw + (size_t) (prev_same ? (r - 1) : r) * idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block(raw_cur, ring, w_k_norm, seqs.pool[r] + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Warp-per-block indexer scoring: score[t, b] = (1/sqrt(idx_dim)) * sum_h relu(q[t, h] . pool[b]).
__global__ void __launch_bounds__(256)
q4_qsa_score_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                    float* __restrict__ score, int score_stride, int max_blocks,
                    int idx_heads, int idx_dim, int idx_block, long long pos,
                    const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
        return;
    }

    const float* kb = idx_pool + (size_t) b * idx_dim;
    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
}

// The same scores for a batch of rows, idx_dim 128 (Qwen4's indexer): a CTA scores 32 rows against 64 pooled blocks
// from shared memory, a thread two rows by four blocks, so a block's 512 bytes are read from memory once a CTA instead
// of once a row. A head's dot product is the 32 four-term partials q4_qsa_score_kernel's lanes form, added in the
// order of its warp_sum (the lane 16 apart first, then 8, 4, 2, 1): the partials are taken in bit-reversed lane order
// and merged as a binary counter merges, so each sum pairs the same two values, and the scores have the same bits.
constexpr int kScT = 32, kScB = 64;
__device__ __forceinline__ int sc_swz(int r, int l) { return ((l ^ r) & 31) * 4; }   // a row's quad l in shared memory

__global__ void __launch_bounds__(256)
q4_qsa_score_tiled_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                          float* __restrict__ score, int score_stride, int max_blocks, int rows, int idx_heads,
                          int idx_dim, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ __align__(16) float sk[kScB][128];
    __shared__ __align__(16) float sq[kScT][128];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * kScB, t0 = blockIdx.y * kScT;
    const long long p0 = at ? at[0] : pos;
    // the pooled blocks this CTA can see: none past the last row's
    const long long nv_last = (p0 + min(t0 + kScT, rows)) / idx_block;
    for (int i = tid; i < kScB * 32; i += 256) {
        const int r = i >> 5, l = i & 31;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < max_blocks && b0 + r < nv_last)
            v = *reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + r) * 128 + l * 4);
        *reinterpret_cast<float4*>(&sk[r][sc_swz(r, l)]) = v;
    }
    float total[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[a][c] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        __syncthreads();
        for (int i = tid; i < kScT * 32; i += 256) {
            const int r = i >> 5, l = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < rows)
                v = *reinterpret_cast<const float4*>(idx_q + ((size_t) (t0 + r) * idx_heads + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sq[r][sc_swz(r, l)]) = v;
        }
        __syncthreads();
        float st[2][4][5];   // a binary counter's partial sums, by level
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int l = ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
            float4 qv[2], kv[4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = ty + 16 * a;
                qv[a] = *reinterpret_cast<const float4*>(&sq[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = tx + 16 * c;
                kv[c] = *reinterpret_cast<const float4*>(&sk[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k4 = kv[c], q4 = qv[a];
                    float v = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5 && ((j >> lvl) & 1); ++lvl) v = st[a][c][lvl] + v;
                    if (lvl < 5) st[a][c][lvl] = v;
                    else total[a][c] += (v > 0.0f ? v : 0.0f);
                }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(idx_dim));   // the argument, not 128.0f: a constant folds to other bits
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ty + 16 * a;
        if (t >= rows) continue;
        const long long nv = (p0 + t + 1) / idx_block;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = b0 + tx + 16 * c;
            if (b >= max_blocks) continue;
            score[(size_t) t * score_stride + b] = b >= nv ? -INFINITY : total[a][c] * inv_sqrt_d;
        }
    }
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 4-pass 8-bit radix top-k over complete blocks [0, nv), emitting selected cells in ascending order + tail cells.
__global__ void __launch_bounds__(256)
q4_qsa_topk_kernel(const float* __restrict__ score, int score_stride,
                   int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                   int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();
    int my_eq = eq_budget - s_b[tid];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel_blocks = gt + my_eq;
    __syncthreads();
    s_a[tid] = sel_blocks;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    __syncthreads();
    int wpos = s_a[tid] * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// The same selection as q4_qsa_topk_kernel, with coalesced reads: the four histogram passes take the scores 256 apart
// (a count does not depend on the order it is made in), and one pass writes the selection in rounds of 256 consecutive
// blocks, ranked by a prefix count over the CTA (a warp's ballot, then the warps before it). Blocks above the threshold
// are taken, and of those equal to it the lowest-numbered, as the per-thread ranges of the other kernel take them.
__global__ void __launch_bounds__(256)
q4_qsa_topk_coal_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = b < nv ? order_key(sc[b]) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) {
            e_before += w < warp ? s_we[w] : 0;
            e_round += s_we[w];
        }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
        for (int w = 0; w < 8; ++w) {
            s_before += w < warp ? s_wg[w] : 0;
            s_round += s_wg[w];
        }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();   // s_we / s_wg are rewritten next round
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Sparse GQA KV loaders (FP16 or Q8_0).
template <bool IS_Q8>
__device__ __forceinline__ void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv,
                                        int dim, int d0, float* out8) {
    if constexpr (IS_Q8) {
        const size_t cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + (size_t) kvh * dim + d0;
        const float sc = __half2float(__ushort_as_half(kq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    }
}

template <bool IS_Q8>
__device__ __forceinline__ float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv,
                                         int dim, int d) {
    if constexpr (IS_Q8) {
        const size_t cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + (size_t) kvh * dim + d];
        const float sc = __half2float(__ushort_as_half(vq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]));
        return float(code) * sc;
    } else {
        return __half2float(__ushort_as_half(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]));
    }
}

// Split-K chunked sparse GQA decode kernel: grid = (n_chunks, n_kv, rows), block = 256.
template <bool IS_Q8, int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                           int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    // Phase 1: scores (8 warps across cells; 32 lanes read 8 consecutive dims = 256 dims coalesced).
    for (int c = warp; c < n_here; c += 8) {
        const size_t row = (size_t) scell[c];
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    // Phase 2: chunk softmax (1 warp per query head), writing transposed spt[c][h] for float4 broadcast in Phase 3.
    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    // Phase 3: weighted V sum (1 thread per output dim d, float4 broadcast of probabilities across heads).
    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Merge partial chunks: grid = (n_head, rows), block = 256.
__global__ void __launch_bounds__(256)
q4_qsa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, float* __restrict__ out,
                    int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = ((size_t) qi * n_head + h) * n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    out[((size_t) qi * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched sparse GQA kernel for prefill (rows > 16): grid = (n_kv, rows), block = 256.
// G8: exactly eight query heads a KV head (Qwen4), the instance with the register path below.
template <bool IS_Q8, int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_batch_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];  // the chunk's weights by key, for float4 reads in the V sum
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    // Eight query heads a KV head (Qwen4): each lane keeps its eight dimensions of the eight queries in registers
    // instead of reading them from shared memory for every key, and the eight dot products are summed across the warp
    // in one transposed reduction (9 shuffles instead of 40). The pairs added are the ones warp_sum() adds (xor 16, 8,
    // 4, 2, 1), so every score has the same bits.
    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    constexpr bool g8 = G8;
    float qr[8][8];
    if constexpr (g8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (g8) {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = (size_t) scell[c];
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (g8) {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

// ---- 4. MTP (blk.40) Input Fusion Kernel ----

__global__ void __launch_bounds__(256)
q4_mtp_eh_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                        const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                        float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const float* er = e + (size_t) t * n_embd;
    const float* hr = h + ((size_t) t * hc + c) * n_embd;
    const float* wh = w_hnorm + (size_t) c * n_embd;
    float* dst = eh_in + ((size_t) t * hc + c) * (size_t) (2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float inv_e = rsqrtf(block_sum_256(sse, part) / float(n_embd) + eps);
    const float inv_h = rsqrtf(block_sum_256(ssh, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

__global__ void __launch_bounds__(256)
q4_split_2d_kernel(const float* __restrict__ in, float* __restrict__ out_a, float* __restrict__ out_b,
                   int na, int nb, int rows) {
    const int width = na + nb;
    const size_t total = (size_t) rows * width;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int) (idx / width);
    const int c = (int) (idx - (size_t) r * width);
    const float v = in[idx];
    if (c < na) out_a[(size_t) r * na + c] = v;
    else out_b[(size_t) r * nb + (c - na)] = v;
}

// ---- 5. Fused GDN Decode Kernels ----

// Fused conv4+SiLU + Q/K L2 norm + alpha/beta gates directly from strided qkv_gate & beta_alpha.
// Grid: conv_heads + 1 blocks, Block: s_dim (128) threads.
__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_kernel(const float* qkv_gate, const float* beta_alpha,
                            const float* __restrict__ conv_w, float* past,
                            float* qkv_out, float* alpha_out, float* beta_out,
                            const float* __restrict__ dt, const float* __restrict__ a,
                            int s_dim, int k_heads, int v_heads, int rows, float eps,
                            float* snap_past, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;

    if (b == conv_heads) {
        // Compute decay (alpha_out) and update share (beta_out) directly from [rows, 2 * v_heads] beta_alpha.
        const int total = rows * v_heads;
        for (int at = d; at < total; at += blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + (size_t) c * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Register-resident double-buffered GDN state update (exact same state layout & math as poly gdn_state_reg_kernel).
// 128 threads/block (4 warps/block -> 1024 blocks for v_heads=32, s_dim=128): 99.8% wave efficiency on 114-SM 4090 D
// and 99.6% on 170-SM 5090 (eliminating the 128-block wave-tail penalty).  Streaming stores (__stcs) for snapshots keep
// write-only snapshot traffic (up to 441 MB/step at window=8) from evicting hot weights out of L2 cache.
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_kernel(const float* qkv, const float* decay,
                        const float* share, float* s, float* out,
                        int dim, int n_head, int k_heads, int rows,
                        float* snap, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (m) __stcs(m + i, nv);
#else
            if (m) m[i] = nv;
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

// Fused per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization directly into out_xq for B.wo.
// Grid: rows * v_heads, Block: s_dim (128 = 4 full warps).
template <bool QUANT>
__global__ void __launch_bounds__(128)
q4_gdn_out_sigmoid_quant_kernel(float* out, const float* qkv_gate,
                                const float* __restrict__ o_norm, QB* out_xq,
                                int s_dim, int v_heads, int conv_dim, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);

    const size_t at = (size_t) bh * s_dim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[(size_t) t * qg_stride + (size_t) conv_dim + (size_t) h * s_dim + d];
    const float y = o / sqrtf(os / float(s_dim) + eps) * o_norm[d] * q4_sigmoid(z);
    out[at] = y;
    if constexpr (QUANT) {
        QB* q_row = out_xq + (size_t) t * (d_inner >> 5);
        q8_put(q_row, h * s_dim + d, y);
    }
}

// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_1_kernel(const float* gate, const float* up,
                            QB* q8, int n, float limit) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t idx = (size_t) blockIdx.y * (size_t) n + (size_t) i;
    const float g = fminf(gate[idx], limit);
    const float u = fminf(fmaxf(up[idx], -limit), limit);
    const float h = g / (1.0f + expf(-g)) * u;
    q8_put(q8 + (size_t) blockIdx.y * (size_t) (n >> 5), i, h);
}

// ---- 6B. Fused GR Down(+Inject) + SiLU(/hc) + Q8_1 Quantization ----

template <int MAX_T, bool QUANT>
__device__ __forceinline__ void gr_down_epilogue(float (&acc)[MAX_T], int r, int hc_lr, int hc, int rows,
                                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                                 float* __restrict__ inject, unsigned* __restrict__ q8_cnt) {
    // Match native_mmvq's exact reduction order: sum warps 1..3 into warp 0 per lane FIRST, then warp_sum across lanes.
    // This makes Q8_0 and Q6_K down projections bit-for-bit identical to native_mmvq.
    __shared__ float part[3][MAX_T][32];
    __shared__ float s_out[MAX_T];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) part[warp - 1][t][lane] = acc[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float v = acc[t];
                v += part[0][t][lane];
                v += part[1][t][lane];
                v += part[2][t][lane];
                v = warp_sum(v);
                if (lane == 0) s_out[t] = v;
            }
        }
    }
    __syncthreads();

    if (r >= hc_lr) {
        if (tid < rows && inject != nullptr) {
            inject[(size_t) tid * hc + (r - hc_lr)] = s_out[tid];
        }
        return;
    }

    const float inv_hc = 1.0f / float(hc);
    if (tid < rows) {
        const float v = s_out[tid] * inv_hc;
        lo[(size_t) tid * hc_lr + r] = v * q4_sigmoid(v);
    }

    if constexpr (QUANT) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (r >> 5);
            is_last = (atomicAdd(c, 1u) == 31u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = r & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(lo + (size_t) t * hc_lr + g0 + lane);
            q8_put(lo_xq + (size_t) t * (hc_lr >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q8_kernel(const Q80B* __restrict__ w, const QB* xn_xq,
                     float* lo, QB* lo_xq,
                     float* inject, unsigned* q8_cnt,
                     int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = hc_dim >> 5;
    const Q80B* wrow = w + (size_t) r * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const int n_pairs = nb << 2;  // 4 VDR=2 pairs per Q8_0 block (exact small_q8_dot layout)
    for (int p = tid; p < n_pairs; p += 128) {
        const int b = p >> 2;
        const int iqs = (p & 3) << 1;
        const Q80B* wb = wrow + b;
        const int v0 = load_int_b2(wb->qs, iqs);
        const int v1 = load_int_b2(wb->qs, iqs + 1);
        const float dw = __half2float(wb->d);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = xn_xq + (size_t) t * nb + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                int sumi = STRATA_DP4A(v0, xqs[iqs], 0);
                sumi = STRATA_DP4A(v1, xqs[iqs + 1], sumi);
                acc[t] += dw * __low2float(xb->ds) * float(sumi);
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q6k_kernel(const Q6KB* __restrict__ w, const QB* xn_xq,
                      float* lo, QB* lo_xq,
                      float* inject, unsigned* q8_cnt,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q6KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = warp; kbx < nb256; kbx += 4) {
        const Q6KB* wb = wrow + kbx;
        const int vl = load_int_b2(wb->ql, lane);
        const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
        const int sc0 = wb->scales[scale_offset];
        const int sc1 = wb->scales[scale_offset + 4];
        const float dw = __half2float(wb->d);
        const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        const int b0 = (kbx << 3) + bq8_offset;
        const int b1 = b0 + 2;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + (size_t) t * nb_q8 + b0;
                const QB* xb1 = xn_xq + (size_t) t * nb_q8 + b1;
                const int u0 = reinterpret_cast<const int*>(xb0->qs)[q_lane];
                const int u1 = reinterpret_cast<const int*>(xb1->qs)[q_lane];
                const float p0 = __low2float(xb0->ds) * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                const float sumf = fmaf(__low2float(xb1->ds), float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                acc[t] += dw * sumf;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_bf16_kernel(const uint16_t* __restrict__ w, const float* xn_f32,
                       float* lo, QB* lo_xq,
                       float* inject, unsigned* q8_cnt,
                       int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t) r * hc_dim);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int j = tid; j < n8; j += 128) {
        const uint4 wv = __ldg(wrow + j);
        const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                      __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
        const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                      __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + (size_t) t * hc_dim + (size_t) j * 8);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                float d = 0.0f;
                d = fmaf(wa.x, x0.x, d); d = fmaf(wa.y, x0.y, d); d = fmaf(wa.z, x0.z, d); d = fmaf(wa.w, x0.w, d);
                d = fmaf(wb.x, x1.x, d); d = fmaf(wb.y, x1.y, d); d = fmaf(wb.z, x1.z, d); d = fmaf(wb.w, x1.w, d);
                acc[t] += d;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

// ---- 6C. Fused GR Up GEMV + Sigmoid Gate + Stream Mean + Q8_1 Quantization ----
// Each block owns 4 consecutive columns (1 warp/column -> n_embd/4 = 512 blocks, saturating 114-SM 4090 D & 170-SM 5090).
// When QUANT is enabled, every 8 blocks (32 columns = 1 Q8_1 block) synchronize via one self-resetting atomic counter.

template <bool QUANT>
__device__ __forceinline__ void gr_up_quant_tail(float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                                                 unsigned* __restrict__ q8_cnt, int d0, int n_embd, int rows) {
    if constexpr (QUANT) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (blockIdx.x >> 3);
            is_last = (atomicAdd(c, 1u) == 7u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = d0 & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(mixed + (size_t) t * n_embd + g0 + lane);
            q8_put(mixed_xq + (size_t) t * (n_embd >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q6k_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq,
                    const float* xn, float* mixed, QB* mixed_xq,
                    unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q6KB* wb = w_up + wrow * nb256 + kbx;
            const int vl = load_int_b2(wb->ql, lane);
            const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
            const int sc0 = wb->scales[scale_offset];
            const int sc1 = wb->scales[scale_offset + 4];
            const float dw = __half2float(wb->d);
            const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int b0 = (kbx << 3) + bq8_offset;
            const int b1 = b0 + 2;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const int u0 = s_u[t][(b0 << 3) + q_lane];
                    const int u1 = s_u[t][(b1 << 3) + q_lane];
                    const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                    const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                    acc[t] += dw * sumf;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q8_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq,
                   const float* xn, float* mixed, QB* mixed_xq,
                   unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const Q80B* wb = wrow + b;
            const int v0 = load_int_b2(wb->qs, iqs);
            const int v1 = load_int_b2(wb->qs, iqs + 1);
            const float dw = __half2float(wb->d);
            const int base = (b << 3) + iqs;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                    sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                    acc[t] += dw * s_d8[t][b] * float(sumi);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_bf16_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32,
                     const float* xn, float* mixed, QB* mixed_xq,
                     unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ __align__(16) float s_lo[MAX_T][512];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 128) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * hc_lr);
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n8; j += 32) {
            const uint4 wv = __ldg(wrow + j);
            const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                          __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
            const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                          __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                    const float4 x0 = x4[0], x1 = x4[1];
                    float dp = 0.0f;
                    dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                    dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                    acc[t] += dp;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

// ---- 6D. Fused MoE Combine (Shared Gate + Routed Sum) + GR Tail Write (+ Optional DFlash2 Tap) ----

template <bool HAS_TAP>
__global__ void __launch_bounds__(128)
q4_moe_combine_gr_write_kernel(float* r,
                               const float* fo,
                               const float* sg,
                               const float* d,
                               const float* w,
                               const float* __restrict__ down_scale,
                               const int32_t* ids,
                               const float* inject,
                               float* tap_out,
                               int64_t tap_stride,
                               int n_embd, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    float fo_i = fo[(size_t) t * (size_t) n_embd + (size_t) i] * q4_sigmoid(sg[t]);
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        s += wk * d[(first + k) * (size_t) n_embd + (size_t) i];
    }
    fo_i += s;

    float tap_s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float* rp = r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd + (size_t) i;
        const float rv = fmaf(fo_i, gw, *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tap_s += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[(size_t) t * (size_t) tap_stride + (size_t) i] = tap_s / float(hc);
    }
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_q8_1_kernel(const float* att, const float* qg, QB* q8, int head_dim, int n_head) {
    pdl_trigger();
    pdl_wait();
    const int d_inner = n_head * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_inner) return;
    const int t = blockIdx.y;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const size_t att_i = (size_t) t * (size_t) d_inner + (size_t) idx;
    const size_t g_i = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) d;
    const float y = att[att_i] * q4_sigmoid(qg[g_i]);
    q8_put(q8 + (size_t) t * (size_t) (d_inner >> 5), idx, y);
}

}  // namespace

// ---- Host Launch Wrappers ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) xq,
                   n_embd, hc, eps);
    } else {
        launch_pdl(q4_gr_norm_kernel<false, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) nullptr,
                   n_embd, hc, eps);
    }
    launched("q4_gr_norm_quant");
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_gr_write_kernel, dim3(rows * hc), dim3(256), 0, cs(stream), r, block_out, inject, n_embd, hc);
    launched("q4_gr_write");
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<true, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) xq, n_embd, hc, eps);
    } else {
        launch_pdl(q4_gr_norm_kernel<true, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) nullptr, n_embd, hc, eps);
    }
    launched("q4_gr_write_norm_quant");
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<true, true><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, (QB*) lo_xq, inject, hc_lr, hc);
    else
        q4_gr_silu_kernel<true, false><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, nullptr, inject, hc_lr, hc);
    launched("q4_gr_split_silu_quant");
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<false, true><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, (QB*) lo_xq, nullptr, hc_lr, hc);
    else
        q4_gr_silu_kernel<false, false><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, nullptr, nullptr, hc_lr, hc);
    launched("q4_gr_silu_quant");
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    if (mixed_xq) {
        if (hc == 4)
            q4_gr_gate_mean_kernel<true, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<true, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, hc);
    } else {
        if (hc == 4)
            q4_gr_gate_mean_kernel<false, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<false, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, hc);
    }
    launched("q4_gr_gate_mean_quant");
}

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_ple_gate_norm_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        ple_k, ple_v, hidden, w_norm_key, w_norm_query, w_norm_conv, gated, conv_in, n_embd, hc, eps);
    launched("q4_ple_gate_norm");
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    if (rows >= 32 && (!snap || !snaps)) {
        q4_ple_conv_res_batch_kernel<<<dim3(grid_div(channels, 256), rows), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil);
        q4_ple_hist_update_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, hist, channels, hlen, rows);
    } else {
        q4_ple_conv_res_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps);
    }
    launched("q4_ple_conv_res");
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    q4_ple_conv_res_seqs_kernel<<<dim3(grid_div(channels, 256), seqs.n), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, seqs, hidden, channels, conv_k, dil);
    launched("q4_ple_conv_res_seqs");
}

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_small_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        q4_idx_pool_only_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool");
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    q4_idx_store_pool_seqs_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs");
}

namespace {
// q4_qsa_score_tiled(): tests compare the kernels; STRATA_QSA_TILED=0 keeps the warp-per-block scoring kernel and
// the per-thread-range top-k
bool g_qsa_score_tiled = [] { const char* v = std::getenv("STRATA_QSA_TILED"); return !(v && std::atoi(v) == 0); }();
}  // namespace

void q4_qsa_score_tiled(bool on) { g_qsa_score_tiled = on; }

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (g_qsa_score_tiled && idx_dim == 128 && rows >= 16) {
        const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
        q4_qsa_score_tiled_kernel<<<tiles, 256, 0, cs(stream)>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        launched("q4_qsa_score");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at);
    launched("q4_qsa_score");
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    if (g_qsa_score_tiled) {
        q4_qsa_topk_coal_kernel<<<rows, 256, 0, cs(stream)>>>(
            score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
        launched("q4_qsa_topk");
        return;
    }
    q4_qsa_topk_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    launched("q4_qsa_topk");
}

namespace {
bool g_qsa_g8 = true;   // q4_qsa_attend_g8(): tests compare the two batch instances
}  // namespace

void q4_qsa_attend_g8(bool on) { g_qsa_g8 = on; }

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * n_head * n_chunks * dim;
    const size_t ml_floats = (size_t) rows * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_split_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        }
        q4_qsa_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, n_chunks, dim, n_head);
    } else {
        const dim3 blocks(n_kv, rows);
        if (G == 8 && g_qsa_g8) {
            if (is_q8)
                q4_qsa_attend_batch_kernel<true, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        }
    }
    launched("q4_qsa_attend");
}

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_mtp_eh_concat_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    launched("q4_mtp_eh_concat");
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = (size_t) rows * (na + nb);
    q4_split_2d_kernel<<<grid_div(total, 256), 256, 0, cs(stream)>>>(in, out_a, out_b, na, nb, rows);
    launched("q4_split_2d");
}

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past, float* snap_state,
                         size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
    launched("q4_gdn_conv_l2_gates");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, state, out, s_dim, v_heads, k_heads, rows, snap_state, stride, sn_s);
    launched("q4_gdn_state_reg");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    launch_pdl(q4_swiglu_clamp_q8_1_kernel, dim3(grid_div(n, 256), rows), dim3(256), 0, cs(stream),
               gate, up, (QB*) q8, n, limit);
    launched("q4_swiglu_clamp_q8_1");
}

template <int MAX_T>
void launch_gr_down_q8(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                       int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_q6k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_bf16(const void* w, const float* xn_f32, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                         int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                      unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                     unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                       unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
    if (lo_xq != nullptr && (q8_cnt == nullptr || lo_xq == xn_xq)) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;

    if (w_type == kTypeQ8_0_Id) {
        if (!xn_xq || (hc_dim % 32) != 0) return false;
        if (rows == 1) launch_gr_down_q8<1>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q8<2>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q8<4>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q8<8>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q8");
        return true;
    }
    if (w_type == kTypeQ6_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q6k<1>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q6k<2>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q6k<4>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q6k<8>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q6k");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!xn_f32 || (hc_dim % 8) != 0 || ((((uintptr_t) w | (uintptr_t) xn_f32) & 15u) != 0)) return false;
        if (rows == 1) launch_gr_down_bf16<1>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_bf16<2>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_bf16<4>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_bf16<8>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_bf16");
        return true;
    }
    return false;
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || n_embd <= 0 || (n_embd % 4) != 0 || hc_lr <= 0 || hc_lr > 512)
        return false;
    if (mixed_xq != nullptr && ((n_embd % 32) != 0 || q8_cnt == nullptr)) return false;
    const int blocks = n_embd >> 2;

    if (w_type == kTypeQ6_K_Id) {
        if (!lo_xq || (hc_lr % 256) != 0) return false;
        if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q6k");
        return true;
    }
    if (w_type == kTypeQ8_0_Id) {
        if (!lo_xq || (hc_lr % 32) != 0) return false;
        if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q8<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q8");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
        if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_bf16");
        return true;
    }
    return false;
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    const dim3 blocks(grid_div(n_embd, 128), rows);
    if (tap_out != nullptr) {
        launch_pdl(q4_moe_combine_gr_write_kernel<true>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        launch_pdl(q4_moe_combine_gr_write_kernel<false>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, (float*) nullptr, int64_t(0), n_embd, n_used, hc);
    }
    launched("q4_moe_combine_gr_write");
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    launch_pdl(q4_mul_sigmoid_q8_1_kernel, dim3(grid_div(d_inner, 256), rows), dim3(256), 0, cs(stream),
               att, qg, (QB*) q8, head_dim, n_head);
    launched("q4_mul_sigmoid_q8_1");
}

namespace {

// ---- 7. Opt-in Looped Qwen4 Cross-Pass Bridge Kernels ----

__global__ void __launch_bounds__(256)
q4_loop_entry_prep_kernel(const float* __restrict__ anchor, const float* __restrict__ s_prev,
                          const float* __restrict__ w_norm_s, const float* __restrict__ w_norm_a,
                          float* __restrict__ cat_in, float* __restrict__ stats,
                          int n_embd, int hc, float eps, int s_hat_mul_ref_rms) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* s_row = s_prev + row_off;
    const float* ws = w_norm_s + w_off;
    const float* wa = w_norm_a + w_off;
    float* ns_out = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    float* na_out = ns_out + hc_dim;

    float ss_s = 0.0f, ss_a = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float sv = s_row[d];
        const float av = a_row[d];
        ss_s += sv * sv;
        ss_a += av * av;
    }
    const float rms_s = sqrtf(block_sum_256(ss_s, part) / float(n_embd) + eps);
    const float rms_a = sqrtf(block_sum_256(ss_a, part) / float(n_embd) + eps);
    const float inv_s = 1.0f / rms_s;
    const float inv_a = 1.0f / rms_a;

    float ss_ns = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ns = s_row[d] * inv_s * ws[d];
        const float na = a_row[d] * inv_a * wa[d];
        ns_out[d] = ns;
        na_out[d] = na;
        ss_ns += ns * ns;
    }
    const float rms_ns = sqrtf(block_sum_256(ss_ns, part) / float(n_embd) + eps);
    if (tid == 0) {
        stats[(size_t) b * 2 + 0] = rms_a;
        stats[(size_t) b * 2 + 1] = s_hat_mul_ref_rms ? rms_a : (rms_a / rms_ns);
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_entry_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ cat_in,
                             const float* __restrict__ delta, const float* __restrict__ stats,
                             const float* __restrict__ gs_tanh, const float* __restrict__ gm_eff,
                             float* __restrict__ out,
                             int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* ns_row = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    const float* d_row = delta + row_off;
    const float* gs = gs_tanh + w_off;
    const float* gm = gm_eff + w_off;
    float* o_row = out + row_off;

    const float rms_a = stats[(size_t) b * 2 + 0];
    const float s_hat_scale = stats[(size_t) b * 2 + 1];
    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float dv = d_row[d];
            ss_d += dv * dv;
        }
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_a / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        const float af = a_row[d];
        const float s_hat = ns_row[d] * s_hat_scale;
        const float dv = d_row[d] * d_scale;
        o_row[d] = af + gs[d] * (s_hat - af) + gm[d] * dv;
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_mixer_combine_kernel(float* __restrict__ x_io, const float* __restrict__ delta,
                             const float* __restrict__ one_plus_dk_eff, const float* __restrict__ gamma_eff,
                             int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    float* x_row = x_io + row_off;
    const float* d_row = delta + row_off;
    const float* opdk = one_plus_dk_eff + w_off;
    const float* gam = gamma_eff + w_off;

    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_x = 0.0f, ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float xv = x_row[d];
            const float dv = d_row[d];
            ss_x += xv * xv;
            ss_d += dv * dv;
        }
        const float rms_x = sqrtf(block_sum_256(ss_x, part) / float(n_embd) + eps);
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_x / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        x_row[d] = opdk[d] * x_row[d] + gam[d] * (d_row[d] * d_scale);
    }
}

__global__ void __launch_bounds__(256)
q4_loop_cd_hidden_kernel(float* __restrict__ s_final, const float* __restrict__ s_ref,
                         float omega, int group_w, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t off = (size_t) b * (size_t) group_w;
    float* mf = s_final + off;
    const float* rf = s_ref + off;

    float ss_orig = 0.0f, ss_ext = 0.0f;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        const float e = m + omega * (m - rf[i]);
        ss_orig += m * m;
        ss_ext += e * e;
    }
    const float rms_orig = sqrtf(block_sum_256(ss_orig, part) / float(group_w) + eps);
    const float rms_ext = sqrtf(block_sum_256(ss_ext, part) / float(group_w) + eps);
    const float scale = rms_orig / rms_ext;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        mf[i] = (m + omega * (m - rf[i])) * scale;
    }
}

}  // namespace

void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_loop_entry_prep_kernel, dim3(rows * hc), dim3(256), 0, cs(stream),
               anchor, s_prev, w_norm_s, w_norm_a, cat_in, stats, n_embd, hc, eps, s_hat_mul_ref_rms ? 1 : 0);
    launched("q4_loop_entry_prep");
}

void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        launch_pdl(q4_loop_entry_combine_kernel<true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    } else {
        launch_pdl(q4_loop_entry_combine_kernel<false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    }
    launched("q4_loop_entry_combine");
}

void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        launch_pdl(q4_loop_mixer_combine_kernel<true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    } else {
        launch_pdl(q4_loop_mixer_combine_kernel<false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    }
    launched("q4_loop_mixer_combine");
}

void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream) {
    if (rows <= 0 || omega == 0.0f) return;
    const int groups = per_stream ? (rows * hc) : rows;
    const int group_w = per_stream ? n_embd : (hc * n_embd);
    launch_pdl(q4_loop_cd_hidden_kernel, dim3(groups), dim3(256), 0, cs(stream),
               s_final, s_ref, omega, group_w, eps);
    launched("q4_loop_cd_hidden");
}

// ---- The MTP draft head screened by a 2-bit copy of the output matrix (q4_head2_*) ----
//
// A guess only has to be the head's most likely token: the window checks it.  The copy holds each Q6_K row of the
// output matrix as 2-bit levels (l - 1.5) * s with an FP16 scale s a 32 values, 640 bytes a row of 2,048 where the
// row has 1,680: every row is scored from it, the rows near the best are scored again from the Q6_K rows, and the
// best of those is the guess.  Its probability is the softmax's, with the other rows at their copies' scores.

namespace {

constexpr int kH2In = 2048;              // the rows' width (a lane takes 64 values)
constexpr int kH2RowCodes = kH2In / 4;   // bytes of 2-bit codes a row
constexpr int kH2RowScales = kH2In / 32; // FP16 scales a row
constexpr int kH2BlockRows = 256;        // rows a score block takes (8 warps of 32)
constexpr int kH2Keep = 4;               // candidates a score block keeps
constexpr int kH2Cand = 64;              // rows scored exactly at most
constexpr float kH2Delta = 5.0f;         // a row is scored exactly when its copy's score is within this of the best

// value i (0 .. 255) of a Q6_K block (210 bytes: ql[128], qh[64], scales[16], d)
__device__ __forceinline__ float h2_q6k(const uint8_t* __restrict__ b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    const float d = __half2float(__ushort_as_half(*(const unsigned short*) (b + 208)));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

__device__ __forceinline__ int h2_level(float w, float s) { return min(3, max(0, (int) floorf(w / s + 2.0f))); }

// a thread a 32-value group: the Q6_K group to 2-bit codes and a scale of least squared error among a few, then
// stretched so the copy's dot products keep the row's length
__global__ void q4_head2_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, uint8_t* __restrict__ codes,
                                     unsigned short* __restrict__ scales) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * kH2RowScales) return;
    const int64_t row = i / kH2RowScales;
    const int g = (int) (i % kH2RowScales);
    const uint8_t* blk = head + (size_t) row * (kH2In / 256) * 210 + (size_t) (g >> 3) * 210;
    float w[32];
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) {
        w[l] = h2_q6k(blk, (g & 7) * 32 + l);
        amax = fmaxf(amax, fabsf(w[l]));
    }
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float sc = __half2float(__float2half(amax / 1.5f * (1.0f - 0.1f * (float) t)));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) h2_level(w[l], sc) - 1.5f) * sc - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = sc;
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    uint32_t c0 = 0, c1 = 0;
    for (int l = 0; l < 32; ++l) {
        const int lv = h2_level(w[l], sh);
        const float r = ((float) lv - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
        if (l < 16) c0 |= (uint32_t) lv << (2 * l);
        else c1 |= (uint32_t) lv << (2 * (l - 16));
    }
    uint32_t* out = (uint32_t*) (codes + (size_t) row * kH2RowCodes + (size_t) g * 8);
    out[0] = c0;
    out[1] = c1;
    scales[(size_t) row * kH2RowScales + g] = __half_as_ushort(__float2half(wr > 0.0f ? sh * sqrtf(ww / wr) : sh));
}

// sum over the 16 values of a code word: levels times x
__device__ __forceinline__ float h2_word(uint32_t c, const float* x) {
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) a = fmaf((float) ((c >> (2 * k)) & 3u), x[k], a);
    return a;
}

// 8 warps of 32 rows: a row's copy score by the whole warp, lane j keeping row j's; then each block's best kH2Keep
// and its rows' max and sum of exp(score - max)
__global__ void __launch_bounds__(256) q4_head2_score_kernel(const uint4* __restrict__ codes, const uint32_t* __restrict__ sc2,
                                                             const float* __restrict__ x, int64_t n_rows,
                                                             float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                                                             float2* __restrict__ part_ms) {
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float xr[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) xr[k] = x[64 * lane + k];
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) gs0 += xr[k], gs1 += xr[32 + k];
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my = -INFINITY;
    constexpr int U = 4;   // rows whose loads are out at once
    for (int j0 = 0; j0 < 32; j0 += U) {
        if (row0 + j0 >= n_rows) break;
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t row = min(row0 + j0 + u, n_rows - 1);   // (a row past the end: scored, not kept)
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            const float a0 = h2_word(c[u].x, xr) + h2_word(c[u].y, xr + 16);
            const float a1 = h2_word(c[u].z, xr + 32) + h2_word(c[u].w, xr + 48);
            float d = s0 * (a0 - 1.5f * gs0) + s1 * (a1 - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
        }
    }
    const int64_t mine = row0 + lane;
    const float m = warp_max(my);
    const float e = my > -INFINITY ? __expf(my - m) : 0.0f;
    const float sum = warp_sum(e);
    // the warp's two best (the lower row of a tie)
    float v = my;
    for (int k = 0; k < 2; ++k) {
        float bv = v;
        int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
        if (bi == (int) mine) v = -INFINITY;
    }
    if (lane == 0) wm[warp] = m, ws[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
        float S = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
        part_ms[blockIdx.x] = make_float2(M, S);
        for (int k = 0; k < kH2Keep; ++k) {
            int b = -1;
            for (int c = 0; c < 16; ++c)
                if (wi[c] != 0x7fffffff && (b < 0 || wv[c] > wv[b] || (wv[c] == wv[b] && wi[c] < wi[b]))) b = c;
            part_val[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wv[b] : -INFINITY;
            part_idx[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wi[b] : -1;
            if (b >= 0) wi[b] = 0x7fffffff;
        }
    }
}

// one block of 256: the candidates within kH2Delta of the best copy score (at most kH2Cand, the best of them),
// scored exactly from the Q6_K rows (a warp a row), the best the guess, its probability the softmax's
__global__ void __launch_bounds__(256) q4_head2_final_kernel(const float* __restrict__ part_val,
                                                             const int32_t* __restrict__ part_idx,
                                                             const float2* __restrict__ part_ms, int n_parts,
                                                             const uint8_t* __restrict__ head, const float* __restrict__ x,
                                                             Likeliest* __restrict__ out) {
    __shared__ float xs[kH2In];
    __shared__ float red[8];
    __shared__ float cv[kH2Cand], ev[kH2Cand];
    __shared__ int ci[kH2Cand];
    __shared__ int n_c;
    __shared__ float thr;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < kH2In; k += 256) xs[k] = x[k];
    // the rows' max and sum
    float M = -INFINITY;
    for (int p = tid; p < n_parts; p += 256) M = fmaxf(M, part_ms[p].x);
    M = warp_max(M);
    if (lane == 0) red[warp] = M;
    __syncthreads();
    M = red[0];
    for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
    __syncthreads();
    float S = 0.0f;
    for (int p = tid; p < n_parts; p += 256)
        if (part_ms[p].x > -INFINITY) S += part_ms[p].y * __expf(part_ms[p].x - M);
    S = warp_sum(S);
    if (lane == 0) red[warp] = S;
    __syncthreads();
    S = 0.0f;
    for (int w = 0; w < 8; ++w) S += red[w];
    // candidates: the copy scores within delta of the best, the delta halved until at most kH2Cand are in it
    const int n_all = n_parts * kH2Keep;
    if (tid == 0) thr = M - kH2Delta;
    __syncthreads();
    for (int tries = 0; tries < 12; ++tries) {
        if (tid == 0) n_c = 0;
        __syncthreads();
        int cnt = 0;
        for (int k = tid; k < n_all; k += 256) cnt += part_idx[k] >= 0 && part_val[k] >= thr;
        atomicAdd(&n_c, cnt);
        __syncthreads();
        const bool ok = n_c <= kH2Cand;
        __syncthreads();
        if (ok) break;
        if (tid == 0) thr = M - (M - thr) * 0.5f;
        __syncthreads();
    }
    if (tid == 0) n_c = 0;
    __syncthreads();
    for (int k = tid; k < n_all; k += 256)
        if (part_idx[k] >= 0 && part_val[k] >= thr) {
            const int at = atomicAdd(&n_c, 1);
            if (at < kH2Cand) ci[at] = part_idx[k], cv[at] = part_val[k];
        }
    __syncthreads();
    const int nc = min(n_c, kH2Cand);
    // exact scores
    for (int c = warp; c < nc; c += 8) {
        const uint8_t* row = head + (size_t) ci[c] * (kH2In / 256) * 210;
        float a = 0.0f;
        for (int i = lane; i < kH2In; i += 32) a = fmaf(h2_q6k(row + (size_t) (i >> 8) * 210, i & 255), xs[i], a);
        a = warp_sum(a);
        if (lane == 0) ev[c] = a;
    }
    __syncthreads();
    if (tid == 0) {
        int b = -1;
        for (int c = 0; c < nc; ++c)
            if (b < 0 || ev[c] > ev[b] || (ev[c] == ev[b] && ci[c] < ci[b])) b = c;
        if (b < 0) {
            out->token = 0;
            out->prob = 0.0f;
        } else {
            const float Mx = fmaxf(M, ev[b]);
            float Z = S * __expf(M - Mx);
            for (int c = 0; c < nc; ++c) Z += __expf(ev[c] - Mx) - __expf(cv[c] - Mx);
            const float top = __expf(ev[b] - Mx);
            out->token = ci[b];
            out->prob = top / fmaxf(Z, top);
        }
    }
}

}  // namespace

size_t q4_head2_bytes(int64_t n_rows) { return (size_t) n_rows * (kH2RowCodes + 2 * kH2RowScales); }

size_t q4_head2_scratch_bytes(int64_t n_rows) {
    const size_t nb = (size_t) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    return nb * kH2Keep * (sizeof(float) + sizeof(int32_t)) + nb * sizeof(float2) + 64;
}

void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream) {
    if (n_in != kH2In) throw std::logic_error("q4_head2_pack: rows of 2,048");
    uint8_t* codes = (uint8_t*) copy;
    unsigned short* scales = (unsigned short*) (codes + (size_t) n_rows * kH2RowCodes);  // FP16 bits
    const int64_t n = n_rows * kH2RowScales;
    q4_head2_pack_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cs(stream)>>>((const uint8_t*) head_q6k, n_rows, codes,
                                                                                 scales);
    launched("q4_head2_pack");
}

void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream) {
    const int nb = (int) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const uint8_t* codes = (const uint8_t*) copy;
    const uint32_t* sc2 = (const uint32_t*) (codes + (size_t) n_rows * kH2RowCodes);
    float2* part_ms = (float2*) scratch;
    float* part_val = (float*) (part_ms + nb);
    int32_t* part_idx = (int32_t*) (part_val + (size_t) nb * kH2Keep);
    q4_head2_score_kernel<<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x, n_rows, part_val, part_idx, part_ms);
    launched("q4_head2_score");
    q4_head2_final_kernel<<<1, 256, 0, cs(stream)>>>(part_val, part_idx, part_ms, nb, (const uint8_t*) head_q6k, x, out);
    launched("q4_head2_final");
}

// ---- 8. Native Unrotated NVFP4-G16 KV Cache Kernels (--kv nvfp4, SM80+ CUDA) ----

namespace {

__global__ void q4_kv_store_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                         uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                         int n_kv, int head_dim, int64_t pos, const long long* __restrict__ at,
                                         int row_off, int ring) {
    const size_t t = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(t * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        const long long base_row = at ? *at : (long long) pos;
        long long dst_row = base_row + (long long) row_off + (long long) t;
        if (ring > 0) dst_row %= ring;
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = (is_v ? v_nvfp4 : k_nvfp4) + ((size_t) dst_row * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

__device__ __forceinline__ void load_k8_nvfp4(const uint8_t* __restrict__ k_nvfp4, size_t row, int kvh, int n_kv,
                                              int dim, int d0, float* out8) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const uint8_t* base = k_nvfp4 + (row * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d0 >> 4)));
    uint32_t w;
    if ((dim & 63) == 0) {
        w = __ldg(reinterpret_cast<const uint32_t*>(base + (d0 >> 1)));
    } else {
        const uint8_t* p = base + (d0 >> 1);
        w = (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
            ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) out8[k] = kv_nvfp4_e2m1_to_f32((w >> (4 * k)) & 0xFu) * sf;
}

__device__ __forceinline__ float load_v1_nvfp4(const uint8_t* __restrict__ v_nvfp4, size_t row, int kvh, int n_kv,
                                               int dim, int d) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const uint8_t* base = v_nvfp4 + (row * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d >> 4)));
    const uint8_t byte = __ldg(base + (d >> 1));
    const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
    return kv_nvfp4_e2m1_to_f32(nib) * sf;
}

// Split-K chunked sparse GQA decode kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                                 int sel_cap, const int32_t* __restrict__ sel_count,
                                 float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                                 int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    for (int c = warp; c < n_here; c += 8) {
        const int cell = scell[c];
        if (cell < 0) {
            if (lane == 0) {
                for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
            }
            continue;
        }
        const size_t row = (size_t) cell;
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const int cell = scell[c];
            if (cell < 0) continue;
            const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Single-pass batched sparse GQA fallback kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                                 int sel_cap, const int32_t* __restrict__ sel_count,
                                 float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if ((lane & 3) == 0) {
                        const int h = ((lane & 4) ? 1 : 0) + ((lane & 8) ? 2 : 0) + ((lane & 16) ? 4 : 0);
                        sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if (lane == 0) {
                        for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
__device__ __forceinline__ void q4_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t q4_pack_h2(float lo_k, float hi_k) {
    const __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// SM80+ exact FP16 Tensor Core QSA prompt attention over NVFP4-G16 KV (HD = 256, 1 <= G <= 16).
// Ported from upstream Niko1221/Strata#7983 (KV_MODE == 6): every finite E2M1 * UE4M3 product is exact in IEEE FP16,
// so K and V sub-blocks dequantize straight into shared __half rows (reusing one 16.9 KB kv buffer -> ~35.4 KB total
// smem, fitting 2 blocks/SM on Ampere/Ada/Hopper/Blackwell), with hi+lo FP16 splitting of Q and P (~1e-6 vs FP64).
__global__ void __launch_bounds__(128)
q4_qsa_attend_nvfp4_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                              const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                              int sel_cap, const int32_t* __restrict__ sel_count, float* __restrict__ out,
                              int n_head, int n_kv, float scale_log2, int ring) {
    constexpr int HD = 256;
    constexpr int CH = 32;
    constexpr int THREADS = 128;
    constexpr int QS = HD + 8;
    constexpr int SUBS = HD / kKvNvfp4Group;   // 16
    constexpr int PACKED = HD / 2;             // 128
    constexpr int BYTES = PACKED + SUBS;       // 144

    __shared__ __align__(16) struct {
        __half qh[16][QS];
        __half ql[16][QS];
        __half kv[CH][QS];
        float s[16][CH + 1];
        float qmax[4];
        float alpha[16];
        float lsum[16];
        float mrow[16];
        int row[CH];
    } S;

    const int qi = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int G = n_head / n_kv;
    q += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    out += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    sel_ids += (size_t) qi * (size_t) sel_cap;
    const int n = __ldg(sel_count + qi);

    const int t = (int) threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // Power-of-two Q rescaling + hi/lo FP16 split (exact scaling, lo stays out of FP16 subnormals).
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if (t < CH) {
            int r = -1;
            if (t < nh) {
                int cell = __ldg(sel_ids + c0 + t);
                if (cell >= 0 && ring > 0) cell %= ring;
                r = cell;
            }
            S.row[t] = r;
        }
        __syncthreads();

        // Dequantize K sub-blocks straight into exact __half rows in S.kv.
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = k_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Q K^T: warp w owns cells [8*w, 8*w + 8) across all 256 dims (16 k-steps of m16n8k16).
        {
            const int cb = warp * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < HD; k0 += 16) {
                uint32_t ah[4], al[4], b[2];
                ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig + 8]);
                q4_mma16816(sc, ah, b);
                q4_mma16816(sc, al, b);
            }
            const int c = cb + 2 * tig;
            const bool v0 = c < nh && S.row[c] >= 0;
            const bool v1 = (c + 1) < nh && S.row[c + 1] >= 0;
            S.s[gid][c]         = v0 ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1]     = v1 ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c]     = v0 ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = v1 ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();

        // Online softmax on S.s (16 rows, 8 threads/row, 4 cells/thread).
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = S.s[r][sub * PER + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = (x[j] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }

        // Dequantize V sub-blocks straight into exact __half rows in S.kv (independent of S.s / softmax state).
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = v_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // P V: warp w owns output dims [64*w, 64*w + 64), P in [0, 1] scaled by 2^14 for exact hi+lo FP16 MMA.
        {
            constexpr float kPScale = 16384.0f;
            constexpr float kPInv = 1.0f / 16384.0f;
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float p00 = S.s[gid][cA] * kPScale,     p01 = S.s[gid][cA + 1] * kPScale;
                const float p10 = S.s[gid + 8][cA] * kPScale, p11 = S.s[gid + 8][cA + 1] * kPScale;
                const float p02 = S.s[gid][cB] * kPScale,     p03 = S.s[gid][cB + 1] * kPScale;
                const float p12 = S.s[gid + 8][cB] * kPScale, p13 = S.s[gid + 8][cB + 1] * kPScale;
                uint32_t ah[4], al[4];
                ah[0] = q4_pack_h2(p00, p01);
                ah[1] = q4_pack_h2(p10, p11);
                ah[2] = q4_pack_h2(p02, p03);
                ah[3] = q4_pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = q4_pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = q4_pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = q4_pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = q4_pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + j * 8 + gid;
                    const __half2 h0 = __halves2half2(S.kv[cA][d], S.kv[cA + 1][d]);
                    const __half2 h1 = __halves2half2(S.kv[cB][d], S.kv[cB + 1][d]);
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                    b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    q4_mma16816(tmp[j], ah, b);
                    q4_mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * kPInv);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * kPInv);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * kPInv);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * kPInv);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        if (gid < G)
            *reinterpret_cast<float2*>(out + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(out + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

bool q4_nvfp4_sm80() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
}
#endif

// Split-K dense causal/whole GQA kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, int64_t pos, const long long* __restrict__ at,
                             int rows, bool whole, float* __restrict__ part_acc, float* __restrict__ part_m,
                             float* __restrict__ part_l, int n_chunks, int keys_per_chunk, int dim, int n_head,
                             int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);
    const long long c_start = (long long) chunk * (long long) keys_per_chunk;
    const long long c_end = min(n_valid, c_start + (long long) keys_per_chunk);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (c_start >= c_end) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -INFINITY;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (long long c0 = c_start; c0 < c_end; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, c_end - c0);

        for (int c = warp; c < n_here; c += 8) {
            long long cell = c0 + c;
            if (ring > 0) cell %= ring;
            const size_t row = (size_t) cell;
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) spt[lane][h] = w0;
            if (lane + 32 < n_here) spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                if ((G & 3) == 0) {
                    const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                    for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                        if (g4 * 4 < G) {
                            const float4 w = p4[g4];
                            acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                            acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                            acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                            acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                        }
                    }
                } else {
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < G) {
        part_m[ml_base + (size_t) tid * n_chunks] = s_m[tid];
        part_l[ml_base + (size_t) tid * n_chunks] = s_l[tid];
    }
    if (tid < dim) {
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_attend_nvfp4_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                             const float* __restrict__ part_l, float* __restrict__ out, float* __restrict__ ml_out,
                             int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t out_row = (size_t) qi * n_head + h;
    const size_t base = out_row * n_chunks;

    float m_max = -INFINITY;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f && m_max > -INFINITY) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    if (ml_out && d == 0) {
        ml_out[2 * out_row + 0] = m_max;
        ml_out[2 * out_row + 1] = l_sum;
    }
    out[out_row * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched dense causal/whole GQA kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, int64_t pos, const long long* __restrict__ at,
                             int rows, bool whole, float* __restrict__ out, float* __restrict__ ml_out,
                             int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (long long c0 = 0; c0 < n_valid; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, n_valid - c0);

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if (ring > 0) cell %= ring;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if (ring > 0) cell %= ring;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (ml_out && tid < G) {
        const size_t out_row = (size_t) qi * n_head + (size_t) kvh * G + tid;
        ml_out[2 * out_row + 0] = s_m[tid];
        ml_out[2 * out_row + 1] = s_l[tid];
    }
    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

bool g_qsa_nvfp4_tc = true;

}  // namespace

void q4_qsa_attend_nvfp4_tc(bool on) { g_qsa_nvfp4_tc = on; }

void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0)
        throw std::invalid_argument("q4_kv_store_nvfp4: head_dim must be a multiple of 16 up to 1024");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, pos, nullptr,
                                                            row_off, ring);
    launched("q4_kv_store_nvfp4");
}

void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || !at)
        throw std::invalid_argument("q4_kv_store_nvfp4_at: invalid geometry or null at");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, 0, at,
                                                            row_off, ring);
    launched("q4_kv_store_nvfp4_at");
}

void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry or null NVFP4 pools");

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
    const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && n_chunks > 0 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (G <= 8)
            q4_qsa_attend_nvfp4_split_kernel<8><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        else
            q4_qsa_attend_nvfp4_split_kernel<16><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        q4_qsa_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, n_chunks, dim, n_head);
        launched("q4_qsa_attend_nvfp4_split");
        return;
    }

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (g_qsa_nvfp4_tc && dim == 256 && q4_nvfp4_sm80()) {
        const float scale_log2 = scale * 1.4426950408889634f;
        const dim3 blocks((unsigned) rows, (unsigned) n_kv);
        q4_qsa_attend_nvfp4_tc_kernel<<<blocks, 128, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, n_head, n_kv, scale_log2, ring);
        launched("q4_qsa_attend_nvfp4_tc");
        return;
    }
#endif

    const dim3 blocks(n_kv, rows);
    if (G == 8 && g_qsa_g8)
        q4_qsa_attend_nvfp4_batch_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_qsa_attend_nvfp4_batch_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else
        q4_qsa_attend_nvfp4_batch_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    launched("q4_qsa_attend_nvfp4_batch");
}

void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole, const long long* at, int room, int ring, float* ml_out) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry or null NVFP4 pools");
    if (at && room < 1)
        throw std::invalid_argument("q4_attend_nvfp4: device position `at` requires room >= 1");

    const int64_t max_keys = at ? (int64_t) room : (pos + (int64_t) rows);
    int keys_per_chunk = kQsaChunk;
    int n_chunks = 0;
    bool use_split = false;
    if (rows <= 16 && part_buf != nullptr && max_keys > 0) {
        while (keys_per_chunk <= 4096) {
            const int64_t nc = (max_keys + keys_per_chunk - 1) / keys_per_chunk;
            if (nc <= 65535) {
                const size_t need = (size_t) rows * (size_t) n_head * (size_t) nc * (size_t) (dim + 2);
                if (need <= part_floats) {
                    n_chunks = (int) nc;
                    use_split = true;
                    break;
                }
            }
            keys_per_chunk <<= 1;
        }
    }

    if (use_split) {
        const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
        const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (G <= 8)
            q4_attend_nvfp4_split_kernel<8><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        else
            q4_attend_nvfp4_split_kernel<16><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        q4_attend_nvfp4_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, ml_out, n_chunks, dim, n_head);
        launched("q4_attend_nvfp4_split");
        return;
    }

    const dim3 blocks(n_kv, rows);
    if (G == 8 && g_qsa_g8)
        q4_attend_nvfp4_batch_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_attend_nvfp4_batch_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else
        q4_attend_nvfp4_batch_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    launched("q4_attend_nvfp4_batch");
}

}  // namespace strata::poly

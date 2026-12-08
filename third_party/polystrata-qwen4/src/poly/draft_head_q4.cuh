// src/poly/draft_head_q4.cuh - CUDA & AMD HIP kernels for opt-in 4-bit (Q4_0) draft LM head & vocab remapping.
//
// Included once inside src/poly/kernels.cu (already compiled into strata-poly, poly_qwen4_test, poly_dflash2_test,
// and poly_regression_test; zero edits to CMake or upstream Strata core).
//
// Layout of planar Q4_0 draft head (`dst_q4`, `nb = n_in / 32`):
//   - codes  [0 .. align256(n_rows * n_in / 2)):  16 bytes (uint4) per 32-element block, standard ggml Q4_0 nibble
//     order (byte i low nibble = q[i], high nibble = q[i + 16], unsigned 0..15 representing (q - 8) * d).
//   - scales [codes_bytes .. +align256(n_rows * nb * 2)):  uint16_t IEEE FP16 scale bits per 32-element block.
//
// Activation scratch (`act_buf`, for up to `max_cols` columns):
//   - xq        [max_cols][n_in] int8_t
//   - xd        [max_cols][nb]   float
//   - xsum_neg8 [max_cols][nb]   int32_t  (-8 * sum_{k=0..31} xq[c][b*32+k])
//
// Precomputing `xsum_neg8` once in activation quantization eliminates all xsum dp4a ops from the inner loop over
// 106K..248K vocabulary rows, while transposing shared-memory `s_xq[NC][8][64]` gives 0 shared-memory bank conflicts.
#pragma once

#include "draft_head_q4.hpp"

#include <cstring>

namespace strata::poly {
namespace {

inline size_t dhq4_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline cudaStream_t dhq4_cs(void* s) { return static_cast<cudaStream_t>(s); }

inline void dhq4_launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__constant__ int8_t kDhq4Iq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

template <typename T>
__device__ __forceinline__ T dhq4_ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float dhq4_f16_bytes(const uint8_t* p) {
    const uint16_t bits = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float dhq4_bf16f(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ void dhq4_k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int dhq4_warp_sum_i32(int x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float dhq4_warp_sum_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float dhq4_warp_max_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

__device__ __forceinline__ float dhq4_block_max_f32(float x, float* part) {
    x = dhq4_warp_max_f32(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = part[0];
        const int nw = (int) (blockDim.x >> 5);
        for (int w = 1; w < nw; ++w) m = fmaxf(m, part[w]);
        part[0] = m;
    }
    __syncthreads();
    const float res = part[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float dhq4_block_sum_f32(float x, float* part) {
    x = dhq4_warp_sum_f32(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = part[0];
        const int nw = (int) (blockDim.x >> 5);
        for (int w = 1; w < nw; ++w) s += part[w];
        part[0] = s;
    }
    __syncthreads();
    const float res = part[0];
    __syncthreads();
    return res;
}

// Dequantize one 32-element block `b` of row `src_r` from any supported GGUF format into `v[32]`.
__device__ __forceinline__ void dhq4_dequant_block32(const uint8_t* __restrict__ src, uint32_t src_type, int n_in,
                                                     int64_t src_r, int b, float (&v)[32]) {
    const int nb = n_in >> 5;
    if (src_type == 0u) {   // F32
        const float* p = reinterpret_cast<const float*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = p[i];
    } else if (src_type == 1u) {   // F16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __half2float(__ushort_as_half(p[i]));
    } else if (src_type == 30u) {   // BF16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = dhq4_bf16f(p[i]);
    } else if (src_type == 6u) {   // Q5_0: 22 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 22u;
        const float d = dhq4_f16_bytes(blk);
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                            ((uint32_t) blk[5] << 24);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[6 + j];
            const int lo = (byte & 15) | (int) (((qh >> j) & 1u) << 4);
            const int hi = (byte >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
            v[j] = d * (float) (lo - 16);
            v[j + 16] = d * (float) (hi - 16);
        }
    } else if (src_type == 8u) {   // Q8_0: 34 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 34u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = d * (float) (int8_t) blk[2 + i];
    } else if (src_type == 12u) {   // Q4_K: 144 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 144u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sb >> 1);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = (sb & 1) ? (qs[l] >> 4) : (qs[l] & 15);
            v[l] = sc * (float) qv - mn;
        }
    } else if (src_type == 13u) {   // Q5_K: 176 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 176u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sb >> 1);
        const uint8_t hmask = (uint8_t) (1u << sb);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = ((sb & 1) ? (qs[l] >> 4) : (qs[l] & 15)) + ((qh[l] & hmask) ? 16 : 0);
            v[l] = sc * (float) qv - mn;
        }
    } else if (src_type == 14u) {   // Q6_K: 210 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 210u;
        const float d = dhq4_f16_bytes(blk + 208);
        const int half = sb >> 2, q_grp = sb & 3;
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int lo = (q_grp & 1) ? ql[l + 32] : ql[l];
            const int q = ((q_grp & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * q_grp)) & 3) << 4);
            v[l] = d * (float) sc[(l >> 4) + 2 * q_grp] * (float) (q - 32);
        }
    } else if (src_type == 20u) {   // IQ4_NL: 18 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            v[j] = d * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = d * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else if (src_type == 23u) {   // IQ4_XS: 136 B / 256
        const int ib = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 136u;
        const float d = dhq4_f16_bytes(blk);
        const uint16_t sh = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = blk + 8 + ib * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            v[j] = dl * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = dl * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = 0.0f;
    }
}

// One thread per 32-element output block: gathers `vocab_dev[out_r]` (or `out_r`), dequantizes, and packs planar Q4_0.
__global__ void dhq4_pack_kernel(const uint8_t* __restrict__ src, uint32_t src_type, int n_in, int64_t src_rows,
                                 const int32_t* __restrict__ vocab_dev, int64_t out_rows,
                                 uint4* __restrict__ codes_u4, uint16_t* __restrict__ scales) {
    const int nb = n_in >> 5;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= out_rows * nb) return;
    const int64_t out_r = bi / nb;
    const int b = (int) (bi % nb);
    const int64_t src_r = vocab_dev ? (int64_t) vocab_dev[out_r] : out_r;
    if (src_r < 0 || src_r >= src_rows) {
        codes_u4[bi] = make_uint4(0u, 0u, 0u, 0u);
        scales[bi] = 0u;
        return;
    }

    if (src_type == 2u) {   // Already Q4_0: exact lossless repack into planar (codes, scales)
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        scales[bi] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const uint8_t* q = blk + 2;
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int o = k * 4;
            w[k] = (uint32_t) q[o] | ((uint32_t) q[o + 1] << 8) | ((uint32_t) q[o + 2] << 16) |
                   ((uint32_t) q[o + 3] << 24);
        }
        codes_u4[bi] = make_uint4(w[0], w[1], w[2], w[3]);
        return;
    }

    float v[32];
    dhq4_dequant_block32(src, src_type, n_in, src_r, b, v);

    // ggml quantize_row_q4_0_ref: d = mx / -8.0f where |mx| = max |v_i|; q = clamp(floor(v / d + 8.5), 0, 15)
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    scales[bi] = __half_as_ushort(__float2half(d));

    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        const uint32_t byte = (uint32_t) (q0 | (q1 << 4));
        w[i >> 2] |= byte << ((i & 3) * 8);
    }
    codes_u4[bi] = make_uint4(w[0], w[1], w[2], w[3]);
}

// Quantizes x[ncols][n_in] into planar int8 xq, float xd, and precomputed int32 xsum_neg8 = -8 * sum(xq_block).
// Grid: dim3((nb + 7) / 8, ncols), Block: 256 (8 warps, 1 warp per 32-element block).
__global__ void __launch_bounds__(256) dhq4_quant_act_kernel(const float* __restrict__ x, int n_in,
                                                             int8_t* __restrict__ xq, float* __restrict__ xd,
                                                             int32_t* __restrict__ xsum_neg8) {
    const int nb = n_in >> 5;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk >= nb) return;

    const float v = x[(size_t) col * n_in + (size_t) blk * 32u + lane];
    const float amax = dhq4_warp_max_f32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    xq[(size_t) col * n_in + (size_t) blk * 32u + lane] = (int8_t) q;
    const int qsum = dhq4_warp_sum_i32(q);
    if (lane == 0) {
        xd[(size_t) col * nb + blk] = d;
        xsum_neg8[(size_t) col * nb + blk] = -8 * qsum;
    }
}

__device__ __forceinline__ int dhq4_dp4a_block(const uint4 w, const int32_t (&x)[8], int init_sum) {
    int s = init_sum;
    s = STRATA_DP4A((int) (w.x & 0x0F0F0F0Fu), x[0], s);
    s = STRATA_DP4A((int) (w.y & 0x0F0F0F0Fu), x[1], s);
    s = STRATA_DP4A((int) (w.z & 0x0F0F0F0Fu), x[2], s);
    s = STRATA_DP4A((int) (w.w & 0x0F0F0F0Fu), x[3], s);
    s = STRATA_DP4A((int) ((w.x >> 4) & 0x0F0F0F0Fu), x[4], s);
    s = STRATA_DP4A((int) ((w.y >> 4) & 0x0F0F0F0Fu), x[5], s);
    s = STRATA_DP4A((int) ((w.z >> 4) & 0x0F0F0F0Fu), x[6], s);
    s = STRATA_DP4A((int) ((w.w >> 4) & 0x0F0F0F0Fu), x[7], s);
    return s;
}

// Specialized fast single-column GEMV for n_in == 2048 (embedded MTP): entire quantized x fits in lane registers
// (20 regs/lane), 8 warps/CTA, 4 pipelined rows per warp for full HBM saturation.
__global__ void __launch_bounds__(256) dhq4_gemv_k2048_c1_kernel(const uint4* __restrict__ codes_u4,
                                                                 const uint16_t* __restrict__ scales,
                                                                 const int32_t* __restrict__ xq_i32,
                                                                 const float* __restrict__ xd,
                                                                 const int32_t* __restrict__ xsum_neg8,
                                                                 int64_t n_rows, float scale,
                                                                 float* __restrict__ y) {
    constexpr int kNb = 64;
    constexpr int kRowsPerWarp = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row0 = ((int64_t) blockIdx.x * 8 + warp) * kRowsPerWarp;
    if (row0 >= n_rows) return;

    int32_t x0[8], x1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x0[k] = xq_i32[(size_t) lane * 8 + k];
        x1[k] = xq_i32[(size_t) (lane + 32) * 8 + k];
    }
    const float xd0 = xd[lane];
    const float xd1 = xd[lane + 32];
    const int32_t xs0 = xsum_neg8[lane];
    const int32_t xs1 = xsum_neg8[lane + 32];

    uint4 w0[kRowsPerWarp], w1[kRowsPerWarp];
    uint16_t h0[kRowsPerWarp], h1[kRowsPerWarp];
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u) {
        const int64_t r = (row0 + u < n_rows) ? (row0 + u) : (n_rows - 1);
        w0[u] = dhq4_ldg(codes_u4 + (size_t) r * kNb + lane);
        w1[u] = dhq4_ldg(codes_u4 + (size_t) r * kNb + 32 + lane);
        h0[u] = dhq4_ldg(scales + (size_t) r * kNb + lane);
        h1[u] = dhq4_ldg(scales + (size_t) r * kNb + 32 + lane);
    }
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u) {
        const int64_t r = row0 + u;
        if (r >= n_rows) break;
        const int s0 = dhq4_dp4a_block(w0[u], x0, xs0);
        const int s1 = dhq4_dp4a_block(w1[u], x1, xs1);
        const float d0 = __half2float(__ushort_as_half(h0[u])) * xd0;
        const float d1 = __half2float(__ushort_as_half(h1[u])) * xd1;
        float acc = fmaf(d0, (float) s0, d1 * (float) s1);
        acc = dhq4_warp_sum_f32(acc);
        if (lane == 0) y[r] = acc * scale;
    }
}

// Multi-column planar Q4_0 GEMV for NC in 1..8, arbitrary n_in % 32 == 0, arbitrary n_rows > 0.
// Shared memory layout `s_xq[NC][8][64]` gives zero bank conflicts across 32 lanes; K is tiled in 64-block (2048)
// chunks (a single tile for Qwen4 N=2048). 8 warps/CTA, 4 rows/warp = 32 rows/CTA amortizing smem staging 32x.
template <int NC>
__global__ void __launch_bounds__(256) dhq4_gemv_nc_kernel(const uint4* __restrict__ codes_u4,
                                                           const uint16_t* __restrict__ scales,
                                                           const int32_t* __restrict__ xq_i32,
                                                           const float* __restrict__ xd,
                                                           const int32_t* __restrict__ xsum_neg8,
                                                           int n_in, int64_t n_rows, float scale,
                                                           float* __restrict__ y) {
    constexpr int kTileBlks = 64;
    constexpr int kRowsPerWarp = 4;
    __shared__ int32_t s_xq[NC][8][kTileBlks];
    __shared__ float s_xd[NC][kTileBlks];
    __shared__ int32_t s_xs[NC][kTileBlks];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;
    const int n_in_i32 = n_in >> 2;
    const int64_t row0 = ((int64_t) blockIdx.x * 8 + warp) * kRowsPerWarp;

    float acc[kRowsPerWarp][NC];
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[u][c] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += kTileBlks) {
        const int tile_nb = min(kTileBlks, nb - b0);
        const int tot_words = NC * tile_nb * 8;
        for (int i = tid; i < tot_words; i += 256) {
            const int w = i & 7;
            const int rem = i >> 3;
            const int tb = rem % tile_nb;
            const int c = rem / tile_nb;
            s_xq[c][w][tb] = xq_i32[(size_t) c * n_in_i32 + (size_t) (b0 + tb) * 8 + w];
        }
        const int tot_blks = NC * tile_nb;
        for (int i = tid; i < tot_blks; i += 256) {
            const int tb = i % tile_nb;
            const int c = i / tile_nb;
            s_xd[c][tb] = xd[(size_t) c * nb + (b0 + tb)];
            s_xs[c][tb] = xsum_neg8[(size_t) c * nb + (b0 + tb)];
        }
        __syncthreads();

        if (row0 < n_rows) {
#pragma unroll
            for (int u = 0; u < kRowsPerWarp; ++u) {
                const int64_t r = row0 + u;
                if (r >= n_rows) break;
                for (int tb = lane; tb < tile_nb; tb += 32) {
                    const size_t idx = (size_t) r * nb + (size_t) (b0 + tb);
                    const uint4 w = dhq4_ldg(codes_u4 + idx);
                    const float dw = __half2float(__ushort_as_half(dhq4_ldg(scales + idx)));
                    const int lo0 = (int) (w.x & 0x0F0F0F0Fu);
                    const int lo1 = (int) (w.y & 0x0F0F0F0Fu);
                    const int lo2 = (int) (w.z & 0x0F0F0F0Fu);
                    const int lo3 = (int) (w.w & 0x0F0F0F0Fu);
                    const int hi0 = (int) ((w.x >> 4) & 0x0F0F0F0Fu);
                    const int hi1 = (int) ((w.y >> 4) & 0x0F0F0F0Fu);
                    const int hi2 = (int) ((w.z >> 4) & 0x0F0F0F0Fu);
                    const int hi3 = (int) ((w.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int s = s_xs[c][tb];
                        s = STRATA_DP4A(lo0, s_xq[c][0][tb], s);
                        s = STRATA_DP4A(lo1, s_xq[c][1][tb], s);
                        s = STRATA_DP4A(lo2, s_xq[c][2][tb], s);
                        s = STRATA_DP4A(lo3, s_xq[c][3][tb], s);
                        s = STRATA_DP4A(hi0, s_xq[c][4][tb], s);
                        s = STRATA_DP4A(hi1, s_xq[c][5][tb], s);
                        s = STRATA_DP4A(hi2, s_xq[c][6][tb], s);
                        s = STRATA_DP4A(hi3, s_xq[c][7][tb], s);
                        acc[u][c] = fmaf(dw * s_xd[c][tb], (float) s, acc[u][c]);
                    }
                }
            }
        }
        if (b0 + kTileBlks < nb) __syncthreads();
    }

    if (row0 < n_rows) {
#pragma unroll
        for (int u = 0; u < kRowsPerWarp; ++u) {
            const int64_t r = row0 + u;
            if (r >= n_rows) break;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = dhq4_warp_sum_f32(acc[u][c]);
                if (lane == 0) y[(size_t) c * n_rows + r] = s * scale;
            }
        }
    }
}

__global__ void dhq4_gather_rows_kernel(const uint8_t* __restrict__ src, int64_t row_bytes,
                                        const int32_t* __restrict__ vocab_dev, int64_t out_rows,
                                        uint8_t* __restrict__ dst) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= out_rows) return;
    const uint8_t* s = src + (size_t) vocab_dev[r] * (size_t) row_bytes;
    uint8_t* d = dst + (size_t) r * (size_t) row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}

__global__ void dhq4_likeliest_remap_kernel(const float* __restrict__ x, int n, const int32_t* __restrict__ vocab_dev,
                                            Likeliest* __restrict__ out) {
    __shared__ float part[32];
    __shared__ int first[32];
    const int n4 = ((uintptr_t) x & 15) == 0 ? n / 4 : 0;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    float m = -INFINITY;
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = 4 * n4 + threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    m = dhq4_block_max_f32(m, part);
    int at = n;
    float sum = 0.0f;
    const auto one = [&](float v, int i) {
        if (v == m) at = min(at, i);
        if (v > m - 20.0f) sum += expf(v - m);
    };
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        one(v.x, 4 * i);
        one(v.y, 4 * i + 1);
        one(v.z, 4 * i + 2);
        one(v.w, 4 * i + 3);
    }
    for (int i = 4 * n4 + threadIdx.x; i < n; i += blockDim.x) one(x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffffu, at, o, 32));
    if ((threadIdx.x & 31) == 0) first[threadIdx.x >> 5] = at;
    sum = dhq4_block_sum_f32(sum, part);
    if (threadIdx.x != 0) return;
    for (int k = 1; k < int(blockDim.x) / 32; ++k) at = min(at, first[k]);
    const int idx = at < n ? at : 0;
    out->token = vocab_dev ? vocab_dev[idx] : idx;
    out->prob = sum > 0.0f ? (1.0f / sum) : 0.0f;
}

}  // namespace

size_t q4_draft_head_bytes(int n_in, int64_t n_rows) {
    if (n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_bytes: n_in must be a positive multiple of 32 and n_rows > 0");
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const size_t scales_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 32) * sizeof(uint16_t));
    return codes_bytes + scales_bytes;
}

size_t q4_draft_head_act_bytes(int n_in, int max_cols) {
    if (n_in <= 0 || (n_in % 32) != 0 || max_cols <= 0)
        throw std::invalid_argument("q4_draft_head_act_bytes: n_in must be a positive multiple of 32 and max_cols > 0");
    const size_t nb = (size_t) (n_in / 32);
    const size_t xq_bytes = dhq4_align256((size_t) max_cols * (size_t) n_in);
    const size_t xd_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(float));
    const size_t xs_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(int32_t));
    return xq_bytes + xd_bytes + xs_bytes;
}

void q4_draft_head_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                        const int32_t* vocab_dev, int64_t out_rows, void* dst_q4, void* stream) {
    if (!head_src || !dst_q4 || n_in <= 0 || src_rows <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_pack: invalid pointer or shape");
    if (!q4_draft_head_type_supported(src_type))
        throw std::invalid_argument("q4_draft_head_pack: unsupported GGUF type " + std::to_string(src_type));
    const int align = q4_draft_head_type_align(src_type);
    if ((n_in % align) != 0)
        throw std::invalid_argument("q4_draft_head_pack: n_in=" + std::to_string(n_in) + " must be a multiple of " +
                                    std::to_string(align) + " for GGUF type " + std::to_string(src_type));
    if (!vocab_dev && out_rows > src_rows)
        throw std::invalid_argument("q4_draft_head_pack: out_rows exceeds src_rows");

    const size_t codes_bytes = dhq4_align256((size_t) out_rows * (size_t) (n_in / 2));
    uint4* codes_u4 = reinterpret_cast<uint4*>(dst_q4);
    uint16_t* scales = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst_q4) + codes_bytes);
    const int64_t total_blks = out_rows * (int64_t) (n_in / 32);
    const unsigned grid = (unsigned) ((total_blks + 255) / 256);
    dhq4_pack_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(static_cast<const uint8_t*>(head_src), src_type, n_in, src_rows,
                                                        vocab_dev, out_rows, codes_u4, scales);
    dhq4_launched("q4_draft_head_pack");
}

void q4_draft_head_gemv(const void* q4_head, const float* x, void* act_buf, float* y, int n_in, int64_t n_rows,
                        int ncols, float scale, void* stream) {
    if (!q4_head || !x || !act_buf || !y || n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0 || ncols <= 0)
        throw std::invalid_argument("q4_draft_head_gemv: invalid pointer or shape");

    const int nb = n_in / 32;
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const uint4* codes_u4 = reinterpret_cast<const uint4*>(q4_head);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(q4_head) + codes_bytes);

    int col0 = 0;
    while (col0 < ncols) {
        const int nc = std::min(8, ncols - col0);
        const size_t xq_bytes = dhq4_align256((size_t) nc * (size_t) n_in);
        const size_t xd_bytes = dhq4_align256((size_t) nc * (size_t) nb * sizeof(float));
        uint8_t* ab = static_cast<uint8_t*>(act_buf);
        int8_t* xq = reinterpret_cast<int8_t*>(ab);
        float* xd = reinterpret_cast<float*>(ab + xq_bytes);
        int32_t* xs = reinterpret_cast<int32_t*>(ab + xq_bytes + xd_bytes);

        const float* x_sub = x + (size_t) col0 * (size_t) n_in;
        float* y_sub = y + (size_t) col0 * (size_t) n_rows;

        dhq4_quant_act_kernel<<<dim3((unsigned) ((nb + 7) / 8), (unsigned) nc), 256, 0, dhq4_cs(stream)>>>(
            x_sub, n_in, xq, xd, xs);
        dhq4_launched("q4_draft_head_quant_act");

        const unsigned grid = (unsigned) ((n_rows + 31) / 32);
        const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(xq);
        if (nc == 1 && n_in == 2048) {
            dhq4_gemv_k2048_c1_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_rows,
                                                                         scale, y_sub);
        } else {
            switch (nc) {
            case 1:
                dhq4_gemv_nc_kernel<1><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 2:
                dhq4_gemv_nc_kernel<2><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 3:
                dhq4_gemv_nc_kernel<3><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 4:
                dhq4_gemv_nc_kernel<4><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 5:
                dhq4_gemv_nc_kernel<5><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 6:
                dhq4_gemv_nc_kernel<6><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            case 7:
                dhq4_gemv_nc_kernel<7><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            default:
                dhq4_gemv_nc_kernel<8><<<grid, 256, 0, dhq4_cs(stream)>>>(codes_u4, scales, xq_i32, xd, xs, n_in,
                                                                          n_rows, scale, y_sub);
                break;
            }
        }
        dhq4_launched("q4_draft_head_gemv");
        col0 += nc;
    }
}

void q4_draft_head_gather_rows(const void* src, int64_t row_bytes, const int32_t* vocab_dev, int64_t out_rows,
                               void* dst, void* stream) {
    if (!src || !vocab_dev || !dst || row_bytes <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_gather_rows: invalid pointer or shape");
    dhq4_gather_rows_kernel<<<(unsigned) out_rows, 256, 0, dhq4_cs(stream)>>>(static_cast<const uint8_t*>(src),
                                                                              row_bytes, vocab_dev, out_rows,
                                                                              static_cast<uint8_t*>(dst));
    dhq4_launched("q4_draft_head_gather_rows");
}

void q4_likeliest_remap(const float* logits, int n, const int32_t* vocab_dev, Likeliest* out, void* stream) {
    if (!logits || !out || n <= 0)
        throw std::invalid_argument("q4_likeliest_remap: invalid pointer or n");
    dhq4_likeliest_remap_kernel<<<1, 1024, 0, dhq4_cs(stream)>>>(logits, n, vocab_dev, out);
    dhq4_launched("q4_likeliest_remap");
}

}  // namespace strata::poly

// src/quant/arm/tmac_neon.cpp - ARM64 NEON T-MAC bit-plane vqtbl1q_u8 LUT kernels (Apple Silicon & Linux ARM64).
//
// Zero-multiply 16-byte register table lookups via vqtbl1q_u8, paired with unsigned biased (+128) uint8 LUT entries
// so even/odd row widening uses vandq_u16 + vsraq_n_u16 (single-instruction shift-right-accumulate), native FP16
// conversion via vcvt_f32_f16 / vcvt_high_f32_f16, and interleaved store via vst2q_f32.
// No STL headers, no static initializers.
#include "strata/quant/tmac.hpp"

#include <arm_neon.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#define TMAC_RESTRICT __restrict
#else
#define TMAC_RESTRICT __restrict__
#endif

#if !defined(__ARM_NEON) || (!defined(__aarch64__) && !defined(_M_ARM64))
#error "tmac_neon.cpp requires AArch64 NEON"
#endif

namespace strata::quant::tmac_detail {
namespace {

inline void store_tile_rows_neon(float* TMAC_RESTRICT dst, float32x4_t fe0, float32x4_t fe1, float32x4_t fe2,
                                 float32x4_t fe3, float32x4_t fo0, float32x4_t fo1, float32x4_t fo2, float32x4_t fo3) {
    // fe0 = [r0,r2,r4,r6], fo0 = [r1,r3,r5,r7] -> vst2q_f32 interleaves to [r0,r1,r2,r3,r4,r5,r6,r7].
    const float32x4x2_t p0 = {{fe0, fo0}};
    const float32x4x2_t p1 = {{fe1, fo1}};
    const float32x4x2_t p2 = {{fe2, fo2}};
    const float32x4x2_t p3 = {{fe3, fo3}};
    vst2q_f32(dst + 0, p0);
    vst2q_f32(dst + 8, p1);
    vst2q_f32(dst + 16, p2);
    vst2q_f32(dst + 24, p3);
}

template <int BITS, int G, bool HAS_BIAS, int NT>
void gemv_tile_neon_impl(const uint8_t* TMAC_RESTRICT tile, int k, const uint8_t* const* luts,
                         const float* const* scales, const float* const* xsums, float* const* out_tiles) {
    constexpr int kNg = G / 4;
    constexpr int kNp = kNg / 2;
    constexpr size_t kPlaneBytes = (size_t) kNp * kTmacTileM;
    constexpr size_t kBlkBytes = (size_t) BITS * kPlaneBytes + (size_t) kTmacTileM * 2u * (HAS_BIAS ? 2u : 1u);
    constexpr uint16_t kBiasSub = (uint16_t) (((1 << BITS) - 1) * kNg * 128);

    const int nb = k / G;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint16x8_t m00ff = vdupq_n_u16(0x00FFu);
    const uint16x8_t vbias = vdupq_n_u16(kBiasSub);

    float32x4_t fe0[NT], fe1[NT], fe2[NT], fe3[NT];
    float32x4_t fo0[NT], fo1[NT], fo2[NT], fo3[NT];
    for (int t = 0; t < NT; ++t) {
        fe0[t] = vdupq_n_f32(0.0f);
        fe1[t] = vdupq_n_f32(0.0f);
        fe2[t] = vdupq_n_f32(0.0f);
        fe3[t] = vdupq_n_f32(0.0f);
        fo0[t] = vdupq_n_f32(0.0f);
        fo1[t] = vdupq_n_f32(0.0f);
        fo2[t] = vdupq_n_f32(0.0f);
        fo3[t] = vdupq_n_f32(0.0f);
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = tile + (size_t) b * kBlkBytes;
#if !defined(_MSC_VER)
        if (b + 1 < nb) {
            const uint8_t* pf = bp + kBlkBytes;
            __builtin_prefetch(pf + 0, 0, 0);
            __builtin_prefetch(pf + 64, 0, 0);
            __builtin_prefetch(pf + 128, 0, 0);
            __builtin_prefetch(pf + 192, 0, 0);
            if constexpr (kBlkBytes > 256) {
                __builtin_prefetch(pf + 256, 0, 0);
                __builtin_prefetch(pf + 320, 0, 0);
            }
            if constexpr (kBlkBytes > 384) {
                __builtin_prefetch(pf + 384, 0, 0);
                __builtin_prefetch(pf + 448, 0, 0);
            }
            if constexpr (kBlkBytes > 512) {
                __builtin_prefetch(pf + 512, 0, 0);
                __builtin_prefetch(pf + 576, 0, 0);
            }
        }
#endif

        // acc_e0: even rows 0,2,...,14; acc_e1: even rows 16,18,...,30
        // acc_o0: odd  rows 1,3,...,15; acc_o1: odd  rows 17,19,...,31
        uint16x8_t acc_e0[NT], acc_e1[NT], acc_o0[NT], acc_o1[NT];
        for (int t = 0; t < NT; ++t) {
            acc_e0[t] = vdupq_n_u16(0);
            acc_e1[t] = vdupq_n_u16(0);
            acc_o0[t] = vdupq_n_u16(0);
            acc_o1[t] = vdupq_n_u16(0);
        }

        const uint8_t* wp = bp;
        for (int pi = 0; pi < BITS; ++pi) {
            if (pi > 0) {
                for (int t = 0; t < NT; ++t) {
                    acc_e0[t] = vshlq_n_u16(acc_e0[t], 1);
                    acc_e1[t] = vshlq_n_u16(acc_e1[t], 1);
                    acc_o0[t] = vshlq_n_u16(acc_o0[t], 1);
                    acc_o1[t] = vshlq_n_u16(acc_o1[t], 1);
                }
            }
            for (int q = 0; q < kNp; ++q) {
                const uint8x16_t w_lo = vld1q_u8(wp);
                const uint8x16_t w_hi = vld1q_u8(wp + 16);
                wp += 32;
                const uint8x16_t i0_lo = vandq_u8(w_lo, m0f);
                const uint8x16_t i0_hi = vandq_u8(w_hi, m0f);
                const uint8x16_t i1_lo = vshrq_n_u8(w_lo, 4);
                const uint8x16_t i1_hi = vshrq_n_u8(w_hi, 4);
                const size_t loff = ((size_t) b * (size_t) kNg + (size_t) (2 * q)) * 16u;
                for (int t = 0; t < NT; ++t) {
                    const uint8_t* lp = luts[t] + loff;
                    const uint8x16_t lut0 = vld1q_u8(lp);
                    const uint8x16_t lut1 = vld1q_u8(lp + 16);

                    const uint16x8_t v0_lo = vreinterpretq_u16_u8(vqtbl1q_u8(lut0, i0_lo));
                    const uint16x8_t v0_hi = vreinterpretq_u16_u8(vqtbl1q_u8(lut0, i0_hi));
                    const uint16x8_t v1_lo = vreinterpretq_u16_u8(vqtbl1q_u8(lut1, i1_lo));
                    const uint16x8_t v1_hi = vreinterpretq_u16_u8(vqtbl1q_u8(lut1, i1_hi));

                    acc_e0[t] = vaddq_u16(acc_e0[t], vandq_u16(v0_lo, m00ff));
                    acc_o0[t] = vsraq_n_u16(acc_o0[t], v0_lo, 8);
                    acc_e1[t] = vaddq_u16(acc_e1[t], vandq_u16(v0_hi, m00ff));
                    acc_o1[t] = vsraq_n_u16(acc_o1[t], v0_hi, 8);

                    acc_e0[t] = vaddq_u16(acc_e0[t], vandq_u16(v1_lo, m00ff));
                    acc_o0[t] = vsraq_n_u16(acc_o0[t], v1_lo, 8);
                    acc_e1[t] = vaddq_u16(acc_e1[t], vandq_u16(v1_hi, m00ff));
                    acc_o1[t] = vsraq_n_u16(acc_o1[t], v1_hi, 8);
                }
            }
        }

        const uint16_t* sc = (const uint16_t*) wp;
        const float16x8_t h_se0 = vreinterpretq_f16_u16(vld1q_u16(sc + 0));
        const float16x8_t h_se1 = vreinterpretq_f16_u16(vld1q_u16(sc + 8));
        const float16x8_t h_so0 = vreinterpretq_f16_u16(vld1q_u16(sc + 16));
        const float16x8_t h_so1 = vreinterpretq_f16_u16(vld1q_u16(sc + 24));
        const float32x4_t se0 = vcvt_f32_f16(vget_low_f16(h_se0));
        const float32x4_t se1 = vcvt_high_f32_f16(h_se0);
        const float32x4_t se2 = vcvt_f32_f16(vget_low_f16(h_se1));
        const float32x4_t se3 = vcvt_high_f32_f16(h_se1);
        const float32x4_t so0 = vcvt_f32_f16(vget_low_f16(h_so0));
        const float32x4_t so1 = vcvt_high_f32_f16(h_so0);
        const float32x4_t so2 = vcvt_f32_f16(vget_low_f16(h_so1));
        const float32x4_t so3 = vcvt_high_f32_f16(h_so1);

        float32x4_t be0, be1, be2, be3, bo0, bo1, bo2, bo3;
        if constexpr (HAS_BIAS) {
            const uint16_t* bi = sc + 32;
            const float16x8_t h_be0 = vreinterpretq_f16_u16(vld1q_u16(bi + 0));
            const float16x8_t h_be1 = vreinterpretq_f16_u16(vld1q_u16(bi + 8));
            const float16x8_t h_bo0 = vreinterpretq_f16_u16(vld1q_u16(bi + 16));
            const float16x8_t h_bo1 = vreinterpretq_f16_u16(vld1q_u16(bi + 24));
            be0 = vcvt_f32_f16(vget_low_f16(h_be0));
            be1 = vcvt_high_f32_f16(h_be0);
            be2 = vcvt_f32_f16(vget_low_f16(h_be1));
            be3 = vcvt_high_f32_f16(h_be1);
            bo0 = vcvt_f32_f16(vget_low_f16(h_bo0));
            bo1 = vcvt_high_f32_f16(h_bo0);
            bo2 = vcvt_f32_f16(vget_low_f16(h_bo1));
            bo3 = vcvt_high_f32_f16(h_bo1);
        }

        for (int t = 0; t < NT; ++t) {
            const int16x8_t ae0 = vreinterpretq_s16_u16(vsubq_u16(acc_e0[t], vbias));
            const int16x8_t ae1 = vreinterpretq_s16_u16(vsubq_u16(acc_e1[t], vbias));
            const int16x8_t ao0 = vreinterpretq_s16_u16(vsubq_u16(acc_o0[t], vbias));
            const int16x8_t ao1 = vreinterpretq_s16_u16(vsubq_u16(acc_o1[t], vbias));
            const float32x4_t ls = vdupq_n_f32(scales[t][b]);

            fe0[t] = vfmaq_f32(fe0[t], vmulq_f32(se0, ls), vcvtq_f32_s32(vmovl_s16(vget_low_s16(ae0))));
            fe1[t] = vfmaq_f32(fe1[t], vmulq_f32(se1, ls), vcvtq_f32_s32(vmovl_high_s16(ae0)));
            fe2[t] = vfmaq_f32(fe2[t], vmulq_f32(se2, ls), vcvtq_f32_s32(vmovl_s16(vget_low_s16(ae1))));
            fe3[t] = vfmaq_f32(fe3[t], vmulq_f32(se3, ls), vcvtq_f32_s32(vmovl_high_s16(ae1)));

            fo0[t] = vfmaq_f32(fo0[t], vmulq_f32(so0, ls), vcvtq_f32_s32(vmovl_s16(vget_low_s16(ao0))));
            fo1[t] = vfmaq_f32(fo1[t], vmulq_f32(so1, ls), vcvtq_f32_s32(vmovl_high_s16(ao0)));
            fo2[t] = vfmaq_f32(fo2[t], vmulq_f32(so2, ls), vcvtq_f32_s32(vmovl_s16(vget_low_s16(ao1))));
            fo3[t] = vfmaq_f32(fo3[t], vmulq_f32(so3, ls), vcvtq_f32_s32(vmovl_high_s16(ao1)));

            if constexpr (HAS_BIAS) {
                const float32x4_t xs = vdupq_n_f32(xsums[t][b]);
                fe0[t] = vfmaq_f32(fe0[t], be0, xs);
                fe1[t] = vfmaq_f32(fe1[t], be1, xs);
                fe2[t] = vfmaq_f32(fe2[t], be2, xs);
                fe3[t] = vfmaq_f32(fe3[t], be3, xs);
                fo0[t] = vfmaq_f32(fo0[t], bo0, xs);
                fo1[t] = vfmaq_f32(fo1[t], bo1, xs);
                fo2[t] = vfmaq_f32(fo2[t], bo2, xs);
                fo3[t] = vfmaq_f32(fo3[t], bo3, xs);
            }
        }
    }

    for (int t = 0; t < NT; ++t) {
        store_tile_rows_neon(out_tiles[t], fe0[t], fe1[t], fe2[t], fe3[t], fo0[t], fo1[t], fo2[t], fo3[t]);
    }
}

template <int BITS, int G, bool HAS_BIAS>
void dispatch_nt_neon(const uint8_t* tile, int k, const uint8_t* const* luts, const float* const* scales,
                      const float* const* xsums, int n_toks, float* const* out_tiles) {
    int t = 0;
    for (; t + 2 <= n_toks; t += 2) {
        gemv_tile_neon_impl<BITS, G, HAS_BIAS, 2>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    }
    if (t < n_toks) {
        gemv_tile_neon_impl<BITS, G, HAS_BIAS, 1>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    }
}

template <int BITS, int G>
void dispatch_bias_neon(const uint8_t* tile, int k, bool has_bias, const uint8_t* const* luts,
                        const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    if (has_bias) dispatch_nt_neon<BITS, G, true>(tile, k, luts, scales, xsums, n_toks, out_tiles);
    else dispatch_nt_neon<BITS, G, false>(tile, k, luts, scales, xsums, n_toks, out_tiles);
}

}  // namespace

void build_lut_neon(const float* TMAC_RESTRICT x, int k, int group_size, uint8_t* TMAC_RESTRICT lut,
                    float* TMAC_RESTRICT lut_scales, float* TMAC_RESTRICT x_sums) {
    const int nb = k / group_size;
    const int ng = group_size / 4;
    static constexpr float kSign0[4] = {-1.0f, 1.0f, -1.0f, 1.0f};
    static constexpr float kSign1[4] = {-1.0f, -1.0f, 1.0f, 1.0f};
    const float32x4_t sign0 = vld1q_f32(kSign0);
    const float32x4_t sign1 = vld1q_f32(kSign1);
    const int32x4_t v128 = vdupq_n_s32(128);
    const int32x4_t vlo = vdupq_n_s32(1);
    const int32x4_t vhi = vdupq_n_s32(255);

    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * group_size;
        float max4 = 0.0f;
        float xsum = 0.0f;
        for (int g = 0; g < ng; ++g) {
            const float x0 = xb[4 * g + 0], x1 = xb[4 * g + 1], x2 = xb[4 * g + 2], x3 = xb[4 * g + 3];
            xsum += x0 + x1 + x2 + x3;
            const float m4 = std::fabs(x0) + std::fabs(x1) + std::fabs(x2) + std::fabs(x3);
            if (m4 > max4) max4 = m4;
        }
        x_sums[b] = xsum;
        lut_scales[b] = max4 / 127.0f;
        const float inv = max4 > 0.0f ? (127.0f / max4) : 0.0f;
        uint8_t* lb = lut + (size_t) b * (size_t) ng * 16u;
        for (int g = 0; g < ng; ++g) {
            const float32x4_t a0 = vmulq_n_f32(sign0, xb[4 * g + 0] * inv);
            const float32x4_t a1 = vmulq_n_f32(sign1, xb[4 * g + 1] * inv);
            const float32x4_t a2 = vdupq_n_f32(xb[4 * g + 2] * inv);
            const float32x4_t a3 = vdupq_n_f32(xb[4 * g + 3] * inv);

            const float32x4_t q0 = vaddq_f32(a0, a1);
            const float32x4_t f0 = vsubq_f32(vsubq_f32(q0, a2), a3);  // idx 0..3
            const float32x4_t f1 = vsubq_f32(vaddq_f32(q0, a2), a3);  // idx 4..7
            const float32x4_t f2 = vaddq_f32(vsubq_f32(q0, a2), a3);  // idx 8..11
            const float32x4_t f3 = vaddq_f32(vaddq_f32(q0, a2), a3);  // idx 12..15

            const int32x4_t i0 = vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(f0), v128), vlo), vhi);
            const int32x4_t i1 = vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(f1), v128), vlo), vhi);
            const int32x4_t i2 = vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(f2), v128), vlo), vhi);
            const int32x4_t i3 = vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(f3), v128), vlo), vhi);

            const uint16x8_t u16_lo = vcombine_u16(vqmovun_s32(i0), vqmovun_s32(i1));
            const uint16x8_t u16_hi = vcombine_u16(vqmovun_s32(i2), vqmovun_s32(i3));
            const uint8x16_t packed = vcombine_u8(vqmovn_u16(u16_lo), vqmovn_u16(u16_hi));
            vst1q_u8(lb + (size_t) g * 16u, packed);
        }
    }
}

void gemv_tile_neon(const uint8_t* tile, int k, int bits, int group_size, bool has_bias, const uint8_t* const* luts,
                    const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    if (group_size == 32) {
        if (bits == 2) dispatch_bias_neon<2, 32>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else if (bits == 3) dispatch_bias_neon<3, 32>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else dispatch_bias_neon<4, 32>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
    } else {
        if (bits == 2) dispatch_bias_neon<2, 64>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else if (bits == 3) dispatch_bias_neon<3, 64>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else dispatch_bias_neon<4, 64>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
    }
}

}  // namespace strata::quant::tmac_detail

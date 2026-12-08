// src/quant/x86/tmac_avx512.cpp - AVX-512BW (512-bit vpshufb) and AVX-512 VBMI (512-bit vpermb) T-MAC kernels.
//
// Compiled in an isolated wide-ISA translation unit (no STL headers, no weak/COMDAT symbols, no static initializers).
// Called only behind runtime CPUID checks in tmac.cpp (caps().avx512 / caps().avx512_vbmi).
#include "strata/quant/tmac.hpp"

#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_MSC_VER)
#define TMAC_RESTRICT __restrict
#else
#define TMAC_RESTRICT __restrict__
#endif

#if !defined(_MSC_VER) && (!defined(__AVX512BW__) || !defined(__AVX512VL__) || !defined(__AVX512VBMI__))
#error "tmac_avx512.cpp needs AVX-512 BW, VL and VBMI"
#endif

namespace strata::quant::tmac_detail {
namespace {

inline void store_tile_rows_zmm(float* dst, __m512 fe, __m512 fo) {
    const __m256 fe0 = _mm512_castps512_ps256(fe);
    const __m256 fe1 = _mm512_extractf32x8_ps(fe, 1);
    const __m256 fo0 = _mm512_castps512_ps256(fo);
    const __m256 fo1 = _mm512_extractf32x8_ps(fo, 1);

    const __m256 lo0 = _mm256_unpacklo_ps(fe0, fo0);
    const __m256 hi0 = _mm256_unpackhi_ps(fe0, fo0);
    _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(lo0, hi0, 0x20));
    _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(lo0, hi0, 0x31));

    const __m256 lo1 = _mm256_unpacklo_ps(fe1, fo1);
    const __m256 hi1 = _mm256_unpackhi_ps(fe1, fo1);
    _mm256_storeu_ps(dst + 16, _mm256_permute2f128_ps(lo1, hi1, 0x20));
    _mm256_storeu_ps(dst + 24, _mm256_permute2f128_ps(lo1, hi1, 0x31));
}

template <int BITS, int G, bool HAS_BIAS, bool USE_VBMI, int NT>
void gemv_tile_512_impl(const uint8_t* TMAC_RESTRICT tile, int k, const uint8_t* const* luts,
                        const float* const* scales, const float* const* xsums, float* const* out_tiles) {
    constexpr int kNg = G / 4;
    constexpr int kNquad = kNg / 4;  // 2 quads (2x64B) for G=32, 4 quads (4x64B) for G=64
    constexpr size_t kPlaneBytes = (size_t) kNquad * 64u;
    constexpr size_t kBlkBytes = (size_t) BITS * kPlaneBytes + (size_t) kTmacTileM * 2u * (HAS_BIAS ? 2u : 1u);
    constexpr int16_t kBiasSub = (int16_t) (((1 << BITS) - 1) * kNg * 128);

    const int nb = k / G;
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i m00ff = _mm512_set1_epi16(0x00FF);
    const __m256i vbias = _mm256_set1_epi16(kBiasSub);

    // For VBMI vpermb: lut64 holds [L[4q+0], L[4q+1], L[4q+2], L[4q+3]].
    // Low 32B of zmm_w index L[4q+0] (even, +0) and L[4q+1] (odd, +16).
    // High 32B of zmm_w index L[4q+2] (even, +32) and L[4q+3] (odd, +48).
    const __m512i off_even =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_setzero_si256()), _mm256_set1_epi8(0x20), 1);
    const __m512i off_odd =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x30), 1);

    __m512 fe[NT], fo[NT];
    for (int t = 0; t < NT; ++t) {
        fe[t] = _mm512_setzero_ps();
        fo[t] = _mm512_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = tile + (size_t) b * kBlkBytes;
        if (b + 1 < nb) {
            const char* pf = (const char*) (bp + kBlkBytes);
            _mm_prefetch(pf + 0, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
            if constexpr (kBlkBytes > 256) {
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 320, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 384) {
                _mm_prefetch(pf + 384, _MM_HINT_T0);
                _mm_prefetch(pf + 448, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 512) {
                _mm_prefetch(pf + 512, _MM_HINT_T0);
                _mm_prefetch(pf + 576, _MM_HINT_T0);
            }
        }

        __m512i acc_e[NT], acc_o[NT];
        for (int t = 0; t < NT; ++t) {
            acc_e[t] = _mm512_setzero_si512();
            acc_o[t] = _mm512_setzero_si512();
        }

        const uint8_t* wp = bp;
        for (int pi = 0; pi < BITS; ++pi) {
            if (pi > 0) {
                for (int t = 0; t < NT; ++t) {
                    acc_e[t] = _mm512_slli_epi16(acc_e[t], 1);
                    acc_o[t] = _mm512_slli_epi16(acc_o[t], 1);
                }
            }
            for (int q = 0; q < kNquad; ++q) {
                const __m512i w = _mm512_loadu_si512((const void*) wp);
                wp += 64;
                const size_t loff = ((size_t) b * (size_t) kNg + (size_t) (4 * q)) * 16u;
                if constexpr (USE_VBMI) {
                    const __m512i i_even = _mm512_ternarylogic_epi32(w, m0f, off_even, 0xEA);
                    const __m512i i_odd = _mm512_ternarylogic_epi32(_mm512_srli_epi16(w, 4), m0f, off_odd, 0xEA);
                    for (int t = 0; t < NT; ++t) {
                        const __m512i lut64 = _mm512_loadu_si512((const void*) (luts[t] + loff));
                        const __m512i ve = _mm512_permutexvar_epi8(i_even, lut64);
                        const __m512i vo = _mm512_permutexvar_epi8(i_odd, lut64);
                        acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(ve, m00ff));
                        acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16(ve, 8));
                        acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(vo, m00ff));
                        acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16(vo, 8));
                    }
                } else {
                    const __m512i i_even = _mm512_and_si512(w, m0f);
                    const __m512i i_odd = _mm512_and_si512(_mm512_srli_epi16(w, 4), m0f);
                    for (int t = 0; t < NT; ++t) {
                        const uint8_t* lp = luts[t] + loff;
                        const __m256i l0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (lp + 0)));
                        const __m256i l1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (lp + 16)));
                        const __m256i l2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (lp + 32)));
                        const __m256i l3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (lp + 48)));
                        const __m512i lut_even = _mm512_inserti64x4(_mm512_castsi256_si512(l0), l2, 1);
                        const __m512i lut_odd = _mm512_inserti64x4(_mm512_castsi256_si512(l1), l3, 1);
                        const __m512i ve = _mm512_shuffle_epi8(lut_even, i_even);
                        const __m512i vo = _mm512_shuffle_epi8(lut_odd, i_odd);
                        acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(ve, m00ff));
                        acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16(ve, 8));
                        acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(vo, m00ff));
                        acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16(vo, 8));
                    }
                }
            }
        }

        const uint16_t* sc = (const uint16_t*) wp;
        const __m512 se = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (sc + 0)));
        const __m512 so = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (sc + 16)));
        __m512 be, bo;
        if constexpr (HAS_BIAS) {
            const uint16_t* bi = sc + 32;
            be = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (bi + 0)));
            bo = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (bi + 16)));
        }

        for (int t = 0; t < NT; ++t) {
            const __m256i ae256 = _mm256_sub_epi16(
                _mm256_add_epi16(_mm512_castsi512_si256(acc_e[t]), _mm512_extracti64x4_epi64(acc_e[t], 1)), vbias);
            const __m256i ao256 = _mm256_sub_epi16(
                _mm256_add_epi16(_mm512_castsi512_si256(acc_o[t]), _mm512_extracti64x4_epi64(acc_o[t], 1)), vbias);

            const __m512 qe = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(ae256));
            const __m512 qo = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(ao256));
            const __m512 ls = _mm512_set1_ps(scales[t][b]);

            fe[t] = _mm512_fmadd_ps(_mm512_mul_ps(se, ls), qe, fe[t]);
            fo[t] = _mm512_fmadd_ps(_mm512_mul_ps(so, ls), qo, fo[t]);

            if constexpr (HAS_BIAS) {
                const __m512 xs = _mm512_set1_ps(xsums[t][b]);
                fe[t] = _mm512_fmadd_ps(be, xs, fe[t]);
                fo[t] = _mm512_fmadd_ps(bo, xs, fo[t]);
            }
        }
    }

    for (int t = 0; t < NT; ++t) store_tile_rows_zmm(out_tiles[t], fe[t], fo[t]);
}

template <int BITS, int G, bool HAS_BIAS, bool USE_VBMI>
void dispatch_nt_512(const uint8_t* tile, int k, const uint8_t* const* luts, const float* const* scales,
                     const float* const* xsums, int n_toks, float* const* out_tiles) {
    int t = 0;
    for (; t + 4 <= n_toks; t += 4) {
        gemv_tile_512_impl<BITS, G, HAS_BIAS, USE_VBMI, 4>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    }
    for (; t + 2 <= n_toks; t += 2) {
        gemv_tile_512_impl<BITS, G, HAS_BIAS, USE_VBMI, 2>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    }
    if (t < n_toks) {
        gemv_tile_512_impl<BITS, G, HAS_BIAS, USE_VBMI, 1>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    }
}

template <int BITS, int G, bool USE_VBMI>
void dispatch_bias_512(const uint8_t* tile, int k, bool has_bias, const uint8_t* const* luts,
                       const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    if (has_bias) dispatch_nt_512<BITS, G, true, USE_VBMI>(tile, k, luts, scales, xsums, n_toks, out_tiles);
    else dispatch_nt_512<BITS, G, false, USE_VBMI>(tile, k, luts, scales, xsums, n_toks, out_tiles);
}

template <bool USE_VBMI>
void dispatch_512(const uint8_t* tile, int k, int bits, int group_size, bool has_bias, const uint8_t* const* luts,
                  const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    if (group_size == 32) {
        if (bits == 2) dispatch_bias_512<2, 32, USE_VBMI>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else if (bits == 3)
            dispatch_bias_512<3, 32, USE_VBMI>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else dispatch_bias_512<4, 32, USE_VBMI>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
    } else {
        if (bits == 2) dispatch_bias_512<2, 64, USE_VBMI>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else if (bits == 3)
            dispatch_bias_512<3, 64, USE_VBMI>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else dispatch_bias_512<4, 64, USE_VBMI>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
    }
}

}  // namespace

void gemv_tile_avx512bw(const uint8_t* tile, int k, int bits, int group_size, bool has_bias, const uint8_t* const* luts,
                        const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    dispatch_512<false>(tile, k, bits, group_size, has_bias, luts, scales, xsums, n_toks, out_tiles);
}

void gemv_tile_avx512vbmi(const uint8_t* tile, int k, int bits, int group_size, bool has_bias,
                          const uint8_t* const* luts, const float* const* scales, const float* const* xsums, int n_toks,
                          float* const* out_tiles) {
    dispatch_512<true>(tile, k, bits, group_size, has_bias, luts, scales, xsums, n_toks, out_tiles);
}

}  // namespace strata::quant::tmac_detail

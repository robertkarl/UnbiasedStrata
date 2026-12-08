// src/quant/tmac.cpp - T-MAC bit-plane packer, scalar reference kernels, and runtime ISA dispatch.
//
// Compiled with baseline flags only (no AVX2 or AVX-512 instructions in this translation unit).
#include "strata/quant/tmac.hpp"

#define STRATA_QUANT_TABLES
#include "internal.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::quant {
namespace {

inline int row_scale_slot(int r) noexcept {
    // Even rows 0,2,...,30 -> slots 0..15; odd rows 1,3,...,31 -> slots 16..31.
    return ((r & 1) << 4) | (r >> 1);
}

struct Q2Mode {
    int group_size = 32;
    bool has_bias = false;
};

Q2Mode resolve_q2_mode() noexcept {
    static const Q2Mode mode = [] {
        Q2Mode m{32, false};
        const char* v = std::getenv("STRATA_TMAC_Q2_MODE");
        if (!v || !*v) return m;
        if (std::strcmp(v, "g32_sym") == 0) return Q2Mode{32, false};
        if (std::strcmp(v, "g64_sym") == 0) return Q2Mode{64, false};
        if (std::strcmp(v, "g32_aff") == 0) return Q2Mode{32, true};
        if (std::strcmp(v, "g64_aff") == 0) return Q2Mode{64, true};
        std::fprintf(stderr, "strata: STRATA_TMAC_Q2_MODE=%s ignored (use g32_sym|g64_sym|g32_aff|g64_aff)\n", v);
        return m;
    }();
    return mode;
}

// Fast Lloyd-Max MSE-optimal quantizer for one group of G floats into B-bit bipolar codes qi in [0, 2^B - 1],
// where reconstructed weight is s * (2 * qi - max_lvl) + m (m = 0 when !has_bias).
void quantize_group(const float* w, int g, int bits, bool has_bias, uint8_t* codes, float& out_scale, float& out_bias) {
    const int max_lvl = (1 << bits) - 1;
    const float fmax = (float) max_lvl;

    if (!has_bias) {
        out_bias = 0.0f;
        float sum_sq = 0.0f;
        float amax = 0.0f;
        for (int i = 0; i < g; ++i) {
            const float a = std::fabs(w[i]);
            sum_sq += w[i] * w[i];
            if (a > amax) amax = a;
        }
        if (amax <= 1e-30f) {
            std::memset(codes, 0, (size_t) g);
            out_scale = 0.0f;
            return;
        }
        float s;
        if (bits == 2) {
            // Optimal Gaussian Lloyd-Max initialization for {-3, -1, +1, +3}: s = 0.50 * rms.
            s = 0.50f * std::sqrt(sum_sq / (float) g);
            if (s <= 1e-30f) s = amax / 3.0f;
            // 1 refinement iteration + final pass (matches 2-iter MSE within 0.0003 on real weights).
            {
                const float thresh = 2.0f * s;
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < g; ++i) {
                    const float x = w[i];
                    const float ax = std::fabs(x);
                    const int hi = ax >= thresh ? 1 : 0;
                    const int pos = x >= 0.0f ? 1 : 0;
                    const int qi = pos ? (2 + hi) : (1 - hi);
                    const float q = (float) (2 * qi - 3);
                    num += x * q;
                    den += q * q;
                }
                s = den > 0.0f ? (num / den) : 0.0f;
                if (s < 0.0f) s = -s;
            }
            const float thresh = 2.0f * s;
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < g; ++i) {
                const float x = w[i];
                const int hi = std::fabs(x) >= thresh ? 1 : 0;
                const int pos = x >= 0.0f ? 1 : 0;
                const int qi = pos ? (2 + hi) : (1 - hi);
                const float q = (float) (2 * qi - 3);
                codes[i] = (uint8_t) qi;
                num += x * q;
                den += q * q;
            }
            out_scale = den > 0.0f ? (num / den) : 0.0f;
            return;
        }
        // B = 3 or 4 symmetric odd bipolar levels: fast inline rounding (no libm nearbyint PLT calls).
        const float half_fmax = 0.5f * fmax;
        s = (0.92f * amax) / fmax;
        {
            const float inv_s = s > 1e-30f ? (0.5f / s) : 0.0f;
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < g; ++i) {
                float t = w[i] * inv_s + half_fmax;
                if (t < 0.0f) t = 0.0f;
                else if (t > fmax) t = fmax;
                const int qi = (int) (t + 0.5f);
                const float q = (float) (2 * qi - max_lvl);
                num += w[i] * q;
                den += q * q;
            }
            s = den > 0.0f ? (num / den) : 0.0f;
        }
        const float inv_s = s > 1e-30f ? (0.5f / s) : 0.0f;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < g; ++i) {
            float t = w[i] * inv_s + half_fmax;
            if (t < 0.0f) t = 0.0f;
            else if (t > fmax) t = fmax;
            const int qi = (int) (t + 0.5f);
            codes[i] = (uint8_t) qi;
            const float q = (float) (2 * qi - max_lvl);
            num += w[i] * q;
            den += q * q;
        }
        out_scale = den > 0.0f ? (num / den) : 0.0f;
        return;
    }

    // Affine: w ~= s * (2 * qi - max_lvl) + m.
    float wmin = w[0], wmax = w[0], wmean = 0.0f;
    for (int i = 0; i < g; ++i) {
        if (w[i] < wmin) wmin = w[i];
        if (w[i] > wmax) wmax = w[i];
        wmean += w[i];
    }
    wmean /= (float) g;
    if (wmax - wmin <= 1e-30f) {
        std::memset(codes, 0, (size_t) g);
        out_scale = 0.0f;
        out_bias = wmean;
        return;
    }
    float m = wmean;
    float var = 0.0f;
    for (int i = 0; i < g; ++i) {
        const float d = w[i] - m;
        var += d * d;
    }
    float s = bits == 2 ? (0.50f * std::sqrt(var / (float) g)) : ((0.92f * 0.5f * (wmax - wmin)) / fmax);
    if (s <= 1e-30f) s = (wmax - wmin) / (2.0f * fmax);

    const float half_fmax = 0.5f * fmax;
    const int n_iters = 1;
    for (int it = 0; it <= n_iters; ++it) {
        float sum_q = 0.0f, sum_qq = 0.0f, sum_wq = 0.0f;
        if (bits == 2) {
            const float thresh = 2.0f * s;
            for (int i = 0; i < g; ++i) {
                const float d = w[i] - m;
                const int hi = std::fabs(d) >= thresh ? 1 : 0;
                const int pos = d >= 0.0f ? 1 : 0;
                const int qi = pos ? (2 + hi) : (1 - hi);
                codes[i] = (uint8_t) qi;
                const float q = (float) (2 * qi - 3);
                sum_q += q;
                sum_qq += q * q;
                sum_wq += w[i] * q;
            }
        } else {
            const float inv_s = s > 1e-30f ? (0.5f / s) : 0.0f;
            for (int i = 0; i < g; ++i) {
                float t = (w[i] - m) * inv_s + half_fmax;
                if (t < 0.0f) t = 0.0f;
                else if (t > fmax) t = fmax;
                const int qi = (int) (t + 0.5f);
                codes[i] = (uint8_t) qi;
                const float q = (float) (2 * qi - max_lvl);
                sum_q += q;
                sum_qq += q * q;
                sum_wq += w[i] * q;
            }
        }
        const float qmean = sum_q / (float) g;
        const float den = sum_qq - sum_q * qmean;
        const float num = sum_wq - (float) g * wmean * qmean;
        if (den > 1e-12f) {
            s = num / den;
            m = wmean - s * qmean;
        } else {
            s = 0.0f;
            m = wmean;
        }
    }
    out_scale = s;
    out_bias = m;
}

// Writes one 32-row x G-element block of codes[32][G], scales[32], biases[32] into the packed tile block at dst.
void emit_block(uint8_t* dst, const uint8_t codes[kTmacTileM][64], const float scales[kTmacTileM],
                const float biases[kTmacTileM], TmacFormat fmt) {
    const int bits = fmt.bits;
    const int g = fmt.group_size;
    const int np = g / 8;  // pairs of 4-element K-groups
    uint8_t* wp = dst;

    // Emit bit-planes MSB down to LSB so the kernel can accumulate via shift-left-add in int16.
    for (int p = bits - 1; p >= 0; --p) {
        for (int q = 0; q < np; ++q) {
            const int k0 = q * 8;
            for (int r = 0; r < kTmacTileM; ++r) {
                const uint8_t* rc = codes[r] + k0;
                const uint8_t lo = (uint8_t) (((rc[0] >> p) & 1u) | (((rc[1] >> p) & 1u) << 1) |
                                              (((rc[2] >> p) & 1u) << 2) | (((rc[3] >> p) & 1u) << 3));
                const uint8_t hi = (uint8_t) (((rc[4] >> p) & 1u) | (((rc[5] >> p) & 1u) << 1) |
                                              (((rc[6] >> p) & 1u) << 2) | (((rc[7] >> p) & 1u) << 3));
                wp[r] = (uint8_t) (lo | (hi << 4));
            }
            wp += kTmacTileM;
        }
    }

    uint16_t* sc = (uint16_t*) wp;
    for (int r = 0; r < kTmacTileM; ++r) sc[row_scale_slot(r)] = fp32_to_fp16(scales[r]);
    wp += kTmacTileM * sizeof(uint16_t);

    if (fmt.has_bias) {
        uint16_t* bi = (uint16_t*) wp;
        for (int r = 0; r < kTmacTileM; ++r) bi[row_scale_slot(r)] = fp32_to_fp16(biases[r]);
    }
}

// Exact zero-loss packer for Q2_0 (64 values/block, c in {0,1,2,3}, w = d * (c - 1) = (d/2)*(2c-3) + (d/2)).
void pack_q2_0_exact(const uint8_t* src, size_t src_row_bytes, int m, int k, TmacFormat fmt, uint8_t* dst) {
    const int nb = k / 64;
    const size_t blk_bytes = tmac_block_bytes(fmt);
    const size_t tile_bytes = (size_t) nb * blk_bytes;
    const int n_tiles = (m + kTmacTileM - 1) / kTmacTileM;

    uint8_t codes[kTmacTileM][64];
    float scales[kTmacTileM];
    float biases[kTmacTileM];

    for (int t = 0; t < n_tiles; ++t) {
        const int r0 = t * kTmacTileM;
        const int nr = std::min(kTmacTileM, m - r0);
        uint8_t* td = dst + (size_t) t * tile_bytes;
        for (int b = 0; b < nb; ++b) {
            std::memset(codes, 0, sizeof codes);
            std::memset(scales, 0, sizeof scales);
            std::memset(biases, 0, sizeof biases);
            for (int r = 0; r < nr; ++r) {
                const block_q2_0& blk = ((const block_q2_0*) (src + (size_t) (r0 + r) * src_row_bytes))[b];
                const float d = fp16_to_fp32(blk.d);
                scales[r] = 0.5f * d;
                biases[r] = 0.5f * d;
                for (int j = 0; j < 64; ++j) codes[r][j] = (blk.qs[j >> 2] >> ((j & 3) * 2)) & 3u;
            }
            emit_block(td + (size_t) b * blk_bytes, codes, scales, biases, fmt);
        }
    }
}

// Exact zero-loss packer for IQ1_S (256 values/superblock, 8 groups of 32: grid in {-1,0,+1}, w = dl*(grid + delta)).
void pack_iq1_s_exact(const uint8_t* src, size_t src_row_bytes, int m, int k, TmacFormat fmt, uint8_t* dst) {
    const int nsb = k / QK_K;
    const int nb = k / 32;
    const size_t blk_bytes = tmac_block_bytes(fmt);
    const size_t tile_bytes = (size_t) nb * blk_bytes;
    const int n_tiles = (m + kTmacTileM - 1) / kTmacTileM;

    uint8_t codes[kTmacTileM][64];
    float scales[kTmacTileM];
    float biases[kTmacTileM];

    for (int t = 0; t < n_tiles; ++t) {
        const int r0 = t * kTmacTileM;
        const int nr = std::min(kTmacTileM, m - r0);
        uint8_t* td = dst + (size_t) t * tile_bytes;
        for (int sb = 0; sb < nsb; ++sb) {
            for (int ib = 0; ib < 8; ++ib) {
                std::memset(codes, 0, sizeof codes);
                std::memset(scales, 0, sizeof scales);
                std::memset(biases, 0, sizeof biases);
                for (int r = 0; r < nr; ++r) {
                    const block_iq1_s& blk = ((const block_iq1_s*) (src + (size_t) (r0 + r) * src_row_bytes))[sb];
                    const float d = fp16_to_fp32(blk.d);
                    const uint16_t qh = blk.qh[ib];
                    const float dl = d * (float) (2 * ((qh >> 12) & 7) + 1);
                    const float delta = (qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
                    scales[r] = 0.5f * dl;
                    biases[r] = dl * (delta + 0.5f);
                    const uint8_t* qs = blk.qs + 4 * ib;
                    for (int l = 0; l < 4; ++l) {
                        const int8_t* grid = (const int8_t*) (iq1s_grid + (qs[l] | (((qh >> (3 * l)) & 7u) << 8)));
                        for (int j = 0; j < 8; ++j) codes[r][8 * l + j] = (uint8_t) (grid[j] + 1);
                    }
                }
                emit_block(td + (size_t) (sb * 8 + ib) * blk_bytes, codes, scales, biases, fmt);
            }
        }
    }
}

void build_lut_scalar(const float* x, int k, int group_size, uint8_t* lut, float* lut_scales, float* x_sums) {
    const int nb = k / group_size;
    const int ng = group_size / 4;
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
            const float a0 = xb[4 * g + 0] * inv;
            const float a1 = xb[4 * g + 1] * inv;
            const float a2 = xb[4 * g + 2] * inv;
            const float a3 = xb[4 * g + 3] * inv;
            uint8_t* dst = lb + (size_t) g * 16u;
            for (int idx = 0; idx < 16; ++idx) {
                const float s0 = (idx & 1) ? a0 : -a0;
                const float s1 = (idx & 2) ? a1 : -a1;
                const float s2 = (idx & 4) ? a2 : -a2;
                const float s3 = (idx & 8) ? a3 : -a3;
                int v = (int) std::nearbyint(s0 + s1 + s2 + s3);
                if (v < -127) v = -127;
                else if (v > 127) v = 127;
                dst[idx] = (uint8_t) (v + 128);
            }
        }
    }
}

void gemv_tile_scalar(const uint8_t* tile, int k, TmacFormat fmt, const uint8_t* const* luts,
                      const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    const int nb = k / fmt.group_size;
    const int ng = fmt.group_size / 4;
    const int np = ng / 2;
    const int bits = fmt.bits;
    const size_t blk_bytes = tmac_block_bytes(fmt);
    const int bias_sub = ((1 << bits) - 1) * ng * 128;

    for (int t = 0; t < n_toks; ++t) std::memset(out_tiles[t], 0, kTmacTileM * sizeof(float));

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = tile + (size_t) b * blk_bytes;
        const uint8_t* sc_ptr = bp + (size_t) bits * (size_t) np * kTmacTileM;
        const uint16_t* w_sc = (const uint16_t*) sc_ptr;
        const uint16_t* w_bi = fmt.has_bias ? (const uint16_t*) (sc_ptr + kTmacTileM * sizeof(uint16_t)) : nullptr;

        float f_sc[kTmacTileM], f_bi[kTmacTileM];
        for (int r = 0; r < kTmacTileM; ++r) {
            const int slot = row_scale_slot(r);
            f_sc[r] = fp16_to_fp32(w_sc[slot]);
            if (fmt.has_bias) f_bi[r] = fp16_to_fp32(w_bi[slot]);
        }

        for (int t = 0; t < n_toks; ++t) {
            int acc[kTmacTileM] = {};
            const uint8_t* lb = luts[t] + (size_t) b * (size_t) ng * 16u;
            const uint8_t* wp = bp;
            for (int pi = 0; pi < bits; ++pi) {
                if (pi > 0) {
                    for (int r = 0; r < kTmacTileM; ++r) acc[r] <<= 1;
                }
                for (int q = 0; q < np; ++q) {
                    const uint8_t* l0 = lb + (size_t) (2 * q + 0) * 16u;
                    const uint8_t* l1 = lb + (size_t) (2 * q + 1) * 16u;
                    for (int r = 0; r < kTmacTileM; ++r) {
                        const uint8_t byte = wp[r];
                        acc[r] += (int) l0[byte & 0x0Fu] + (int) l1[byte >> 4];
                    }
                    wp += kTmacTileM;
                }
            }
            const float ls = scales[t][b];
            const float xs = fmt.has_bias ? xsums[t][b] : 0.0f;
            float* out = out_tiles[t];
            for (int r = 0; r < kTmacTileM; ++r) {
                const int s_int = acc[r] - bias_sub;
                out[r] += (f_sc[r] * ls) * (float) s_int;
                if (fmt.has_bias) out[r] += f_bi[r] * xs;
            }
        }
    }
}

}  // namespace

bool tmac_isa_ok(TmacIsa isa) noexcept {
    const Caps& c = caps();
    switch (isa) {
    case TmacIsa::Scalar: return true;
#ifdef STRATA_QUANT_X86_TIERS
    case TmacIsa::Avx2: return c.avx2;
    case TmacIsa::Avx512Bw: return c.avx512;
    case TmacIsa::Avx512Vbmi: return c.avx512_vbmi;
#endif
#ifdef STRATA_QUANT_ARM_TIERS
    case TmacIsa::Neon: return c.neon && c.dotprod;
#endif
    default: return false;
    }
}

TmacIsa tmac_best_isa() noexcept {
    static const TmacIsa best = [] {
        if (const char* v = std::getenv("STRATA_TMAC_ISA"); v && *v && std::strcmp(v, "auto") != 0) {
            if (std::strcmp(v, "scalar") == 0) return TmacIsa::Scalar;
            if (std::strcmp(v, "avx2") == 0 && tmac_isa_ok(TmacIsa::Avx2)) return TmacIsa::Avx2;
            if (std::strcmp(v, "avx512bw") == 0 && tmac_isa_ok(TmacIsa::Avx512Bw)) return TmacIsa::Avx512Bw;
            if (std::strcmp(v, "avx512") == 0 && tmac_isa_ok(TmacIsa::Avx512Bw)) return TmacIsa::Avx512Bw;
            if (std::strcmp(v, "avx512vbmi") == 0 && tmac_isa_ok(TmacIsa::Avx512Vbmi)) return TmacIsa::Avx512Vbmi;
            if (std::strcmp(v, "vbmi") == 0 && tmac_isa_ok(TmacIsa::Avx512Vbmi)) return TmacIsa::Avx512Vbmi;
            if (std::strcmp(v, "neon") == 0 && tmac_isa_ok(TmacIsa::Neon)) return TmacIsa::Neon;
        }
        // Prefer AVX-512 VBMI (vpermb) -> AVX-512BW (vpshufb) -> AVX2 -> ARM64 NEON (vqtbl1q_u8).
        if (tmac_isa_ok(TmacIsa::Avx512Vbmi)) return TmacIsa::Avx512Vbmi;
        if (tmac_isa_ok(TmacIsa::Avx512Bw)) return TmacIsa::Avx512Bw;
        if (tmac_isa_ok(TmacIsa::Avx2)) return TmacIsa::Avx2;
        if (tmac_isa_ok(TmacIsa::Neon)) return TmacIsa::Neon;
        return TmacIsa::Scalar;
    }();
    return best;
}

const char* tmac_isa_name(TmacIsa isa) noexcept {
    switch (isa) {
    case TmacIsa::Scalar: return "scalar";
    case TmacIsa::Avx2: return "avx2";
    case TmacIsa::Avx512Bw: return "avx512bw";
    case TmacIsa::Avx512Vbmi: return "avx512vbmi";
    case TmacIsa::Neon: return "neon";
    }
    return "?";
}

TmacFormat tmac_format_for(Type t, bool force_q2) noexcept {
    if (t == Type::Q2_0) return TmacFormat{2, 64, true};
    if (t == Type::IQ1_S || t == Type::IQ1_M) return TmacFormat{2, 32, true};
    if (force_q2) {
        const Q2Mode m = resolve_q2_mode();
        return TmacFormat{2, m.group_size, m.has_bias};
    }
    switch (t) {
    case Type::Q2_K:
        return TmacFormat{2, 32, true};
    case Type::IQ2_XXS:
    case Type::IQ2_XS:
    case Type::IQ2_S:
        return TmacFormat{3, 32, false};
    case Type::Q3_K:
    case Type::IQ3_XXS:
    case Type::IQ3_S:
        return TmacFormat{3, 32, false};
    default:
        // 4-bit and higher (NVFP4, MXFP4, IQ4_NL, IQ4_XS, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0): 4-plane symmetric (4.5 bpw).
        return TmacFormat{4, 32, false};
    }
}

size_t tmac_block_bytes(TmacFormat fmt) noexcept {
    if (!fmt.valid()) return 0;
    const size_t plane_bytes = (size_t) fmt.bits * (size_t) (fmt.group_size / 8) * kTmacTileM;
    const size_t meta_bytes = (size_t) kTmacTileM * sizeof(uint16_t) * (fmt.has_bias ? 2u : 1u);
    return plane_bytes + meta_bytes;
}

size_t tmac_tile_bytes(int k, TmacFormat fmt) noexcept {
    if (!fmt.valid() || k <= 0 || (k % fmt.group_size) != 0) return 0;
    return (size_t) (k / fmt.group_size) * tmac_block_bytes(fmt);
}

size_t tmac_packed_bytes(int m, int k, TmacFormat fmt) noexcept {
    if (m <= 0) return 0;
    const size_t tb = tmac_tile_bytes(k, fmt);
    if (tb == 0) return 0;
    const size_t n_tiles = (size_t) ((m + kTmacTileM - 1) / kTmacTileM);
    return n_tiles * tb;
}

bool tmac_pack_floats(const float* src, int m, int k, TmacFormat fmt, uint8_t* dst) {
    if (!src || !dst || m <= 0 || !fmt.valid() || k <= 0 || (k % fmt.group_size) != 0) return false;
    const int nb = k / fmt.group_size;
    const size_t blk_bytes = tmac_block_bytes(fmt);
    const size_t tile_bytes = (size_t) nb * blk_bytes;
    const int n_tiles = (m + kTmacTileM - 1) / kTmacTileM;

    uint8_t codes[kTmacTileM][64];
    float scales[kTmacTileM];
    float biases[kTmacTileM];

    for (int t = 0; t < n_tiles; ++t) {
        const int r0 = t * kTmacTileM;
        const int nr = std::min(kTmacTileM, m - r0);
        uint8_t* td = dst + (size_t) t * tile_bytes;
        for (int b = 0; b < nb; ++b) {
            std::memset(codes, 0, sizeof codes);
            std::memset(scales, 0, sizeof scales);
            std::memset(biases, 0, sizeof biases);
            for (int r = 0; r < nr; ++r) {
                const float* row = src + (size_t) (r0 + r) * (size_t) k + (size_t) b * (size_t) fmt.group_size;
                quantize_group(row, fmt.group_size, fmt.bits, fmt.has_bias, codes[r], scales[r], biases[r]);
            }
            emit_block(td + (size_t) b * blk_bytes, codes, scales, biases, fmt);
        }
    }
    return true;
}

bool tmac_pack_matrix(Type src_type, const void* src, size_t src_row_bytes, int m, int k, TmacFormat fmt, uint8_t* dst) {
    if (!src || !dst || m <= 0 || !fmt.valid() || k <= 0 || (k % fmt.group_size) != 0) return false;
    const uint8_t* sp = (const uint8_t*) src;

    // Fast exact paths (no dequant + Lloyd-Max needed).
    if (src_type == Type::Q2_0 && fmt.bits == 2 && fmt.group_size == 64 && fmt.has_bias) {
        pack_q2_0_exact(sp, src_row_bytes, m, k, fmt, dst);
        return true;
    }
    if (src_type == Type::IQ1_S && fmt.bits == 2 && fmt.group_size == 32 && fmt.has_bias && (k % QK_K) == 0) {
        pack_iq1_s_exact(sp, src_row_bytes, m, k, fmt, dst);
        return true;
    }

    const bool is_float = src_type == Type::F32 || src_type == Type::F16 || src_type == Type::BF16;
    if (!is_float && !can_dequant(src_type)) return false;

    const int nb = k / fmt.group_size;
    const size_t blk_bytes = tmac_block_bytes(fmt);
    const size_t tile_bytes = (size_t) nb * blk_bytes;
    const int n_tiles = (m + kTmacTileM - 1) / kTmacTileM;

    // Tile-local float scratch (32 * K floats = 288 KB max for K=2304): avoids allocating the entire matrix.
    std::vector<float> tile_f((size_t) kTmacTileM * (size_t) k);
    uint8_t codes[kTmacTileM][64];
    float scales[kTmacTileM];
    float biases[kTmacTileM];

    for (int t = 0; t < n_tiles; ++t) {
        const int r0 = t * kTmacTileM;
        const int nr = std::min(kTmacTileM, m - r0);
        for (int r = 0; r < nr; ++r) {
            const uint8_t* row_src = sp + (size_t) (r0 + r) * src_row_bytes;
            float* row_dst = tile_f.data() + (size_t) r * (size_t) k;
            if (src_type == Type::F32) {
                std::memcpy(row_dst, row_src, (size_t) k * sizeof(float));
            } else if (src_type == Type::F16) {
                const uint16_t* h = (const uint16_t*) row_src;
                for (int i = 0; i < k; ++i) row_dst[i] = fp16_to_fp32(h[i]);
            } else if (src_type == Type::BF16) {
                const uint16_t* h = (const uint16_t*) row_src;
                for (int i = 0; i < k; ++i) row_dst[i] = f32_from_bits((uint32_t) h[i] << 16);
            } else {
                dequant_row(src_type, row_src, row_dst, k);
            }
        }
        uint8_t* td = dst + (size_t) t * tile_bytes;
        for (int b = 0; b < nb; ++b) {
            std::memset(codes, 0, sizeof codes);
            std::memset(scales, 0, sizeof scales);
            std::memset(biases, 0, sizeof biases);
            for (int r = 0; r < nr; ++r) {
                const float* row = tile_f.data() + (size_t) r * (size_t) k + (size_t) b * (size_t) fmt.group_size;
                quantize_group(row, fmt.group_size, fmt.bits, fmt.has_bias, codes[r], scales[r], biases[r]);
            }
            emit_block(td + (size_t) b * blk_bytes, codes, scales, biases, fmt);
        }
    }
    return true;
}

void tmac_build_lut(const float* x, int k, int group_size, uint8_t* lut, float* lut_scales, float* x_sums,
                    TmacIsa isa) {
#ifdef STRATA_QUANT_X86_TIERS
    if (isa != TmacIsa::Scalar && tmac_isa_ok(TmacIsa::Avx2)) {
        tmac_detail::build_lut_avx2(x, k, group_size, lut, lut_scales, x_sums);
        return;
    }
#elif defined(STRATA_QUANT_ARM_TIERS)
    if (isa == TmacIsa::Neon && tmac_isa_ok(TmacIsa::Neon)) {
        tmac_detail::build_lut_neon(x, k, group_size, lut, lut_scales, x_sums);
        return;
    }
#else
    (void) isa;
#endif
    build_lut_scalar(x, k, group_size, lut, lut_scales, x_sums);
}

void tmac_gemv_tile(const uint8_t* tile, int k, TmacFormat fmt, const uint8_t* const* luts,
                    const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles,
                    TmacIsa isa) {
    if (n_toks <= 0) return;
#ifdef STRATA_QUANT_X86_TIERS
    if (isa == TmacIsa::Avx512Vbmi && tmac_isa_ok(TmacIsa::Avx512Vbmi)) {
        tmac_detail::gemv_tile_avx512vbmi(tile, k, fmt.bits, fmt.group_size, fmt.has_bias, luts, scales, xsums, n_toks,
                                          out_tiles);
        return;
    }
    if ((isa == TmacIsa::Avx512Bw || isa == TmacIsa::Avx512Vbmi) && tmac_isa_ok(TmacIsa::Avx512Bw)) {
        tmac_detail::gemv_tile_avx512bw(tile, k, fmt.bits, fmt.group_size, fmt.has_bias, luts, scales, xsums, n_toks,
                                        out_tiles);
        return;
    }
    if (isa != TmacIsa::Scalar && tmac_isa_ok(TmacIsa::Avx2)) {
        tmac_detail::gemv_tile_avx2(tile, k, fmt.bits, fmt.group_size, fmt.has_bias, luts, scales, xsums, n_toks,
                                    out_tiles);
        return;
    }
#elif defined(STRATA_QUANT_ARM_TIERS)
    if (isa == TmacIsa::Neon && tmac_isa_ok(TmacIsa::Neon)) {
        tmac_detail::gemv_tile_neon(tile, k, fmt.bits, fmt.group_size, fmt.has_bias, luts, scales, xsums, n_toks,
                                    out_tiles);
        return;
    }
#else
    (void) isa;
#endif
    gemv_tile_scalar(tile, k, fmt, luts, scales, xsums, n_toks, out_tiles);
}

}  // namespace strata::quant

// tests/quant/tmac_test.cpp - unit tests for T-MAC bit-plane packing, LUT construction, and AVX2 / AVX-512BW /
// AVX-512 VBMI kernel parity against scalar reference and FP32 dot products.
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/tmac.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;

namespace {

uint16_t rand_scale_half(std::mt19937& rng) {
    return (uint16_t) (((rng() & 1u) << 15) | ((10u + rng() % 6u) << 10) | (rng() & 0x3ffu));
}

bool fill_gguf_blocks(Q::Type t, std::vector<uint8_t>& buf, int total_blocks, std::mt19937& rng) {
    for (uint8_t& b : buf) b = (uint8_t) rng();
    const Q::TypeInfo* ti = Q::type_info((int) t);
    if (!ti) return false;
    for (int i = 0; i < total_blocks; ++i) {
        uint8_t* p = buf.data() + (size_t) i * ti->bytes;
        auto put_h = [&](size_t off) {
            const uint16_t h = rand_scale_half(rng);
            std::memcpy(p + off, &h, 2);
        };
        switch (t) {
        case Q::Type::Q2_0:
        case Q::Type::IQ1_S:
        case Q::Type::IQ2_XXS:
        case Q::Type::IQ2_XS:
        case Q::Type::IQ2_S:
        case Q::Type::IQ3_XXS:
        case Q::Type::IQ3_S:
        case Q::Type::IQ4_NL:
        case Q::Type::IQ4_XS:
            put_h(0);
            break;
        case Q::Type::Q2_K:
            put_h(80);
            put_h(82);
            break;
        case Q::Type::Q3_K:
            put_h(108);
            break;
        case Q::Type::Q4_K:
            put_h(0);
            put_h(2);
            break;
        case Q::Type::NVFP4:
            for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (48 + (rng() % 40));
            break;
        case Q::Type::MXFP4:
            p[0] = (uint8_t) (118 + (rng() % 16));
            break;
        default:
            return false;
        }
    }
    return true;
}

double vec_cos(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

double vec_rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double diff = 0.0, na = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        diff += d * d;
        na += (double) a[i] * a[i];
    }
    return na > 0.0 ? std::sqrt(diff / na) : std::sqrt(diff);
}

int test_lut_parity(std::mt19937& rng) {
    const Q::TmacIsa lut_isas[] = {Q::TmacIsa::Avx2, Q::TmacIsa::Neon};
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (Q::TmacIsa isa : lut_isas) {
        if (!Q::tmac_isa_ok(isa)) continue;
        for (int g : {32, 64}) {
            for (int k : {256, 1152, 2304}) {
                std::vector<float> x((size_t) k);
                for (float& v : x) v = nd(rng);
                x[7] *= 7.5f;
                x[k - 13] *= -9.0f;

                std::vector<uint8_t> l_ref(Q::tmac_lut_bytes(k)), l_simd(Q::tmac_lut_bytes(k));
                std::vector<float> s_ref(Q::tmac_lut_blocks(k, g)), s_simd(Q::tmac_lut_blocks(k, g));
                std::vector<float> sum_ref(Q::tmac_lut_blocks(k, g)), sum_simd(Q::tmac_lut_blocks(k, g));

                Q::tmac_build_lut(x.data(), k, g, l_ref.data(), s_ref.data(), sum_ref.data(), Q::TmacIsa::Scalar);
                Q::tmac_build_lut(x.data(), k, g, l_simd.data(), s_simd.data(), sum_simd.data(), isa);

                int max_byte_diff = 0;
                for (size_t i = 0; i < l_ref.size(); ++i) {
                    const int d = std::abs((int) l_ref[i] - (int) l_simd[i]);
                    if (d > max_byte_diff) max_byte_diff = d;
                }
                // FMA / rounding tie differences can be at most 1 LSB on rare half-integer ties.
                if (max_byte_diff > 1) {
                    std::printf("FAIL lut parity isa=%s g=%d k=%d max_byte_diff=%d\n", Q::tmac_isa_name(isa), g, k,
                                max_byte_diff);
                    ++bad;
                }
                for (size_t i = 0; i < s_ref.size(); ++i) {
                    if (std::fabs(s_ref[i] - s_simd[i]) > 1e-6f * (1.f + std::fabs(s_ref[i])) ||
                        std::fabs(sum_ref[i] - sum_simd[i]) > 1e-4f * (1.f + std::fabs(sum_ref[i]))) {
                        std::printf("FAIL lut scale/sum parity isa=%s g=%d k=%d b=%zu\n", Q::tmac_isa_name(isa), g, k,
                                    i);
                        ++bad;
                        break;
                    }
                }
            }
        }
    }
    return bad;
}

int test_kernel_isa_parity(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const Q::TmacIsa isas[] = {Q::TmacIsa::Avx2, Q::TmacIsa::Avx512Bw, Q::TmacIsa::Avx512Vbmi, Q::TmacIsa::Neon};
    const Q::TmacFormat fmts[] = {
        {2, 32, false}, {2, 32, true}, {2, 64, false}, {2, 64, true},
        {3, 32, false}, {3, 32, true}, {3, 64, false}, {3, 64, true},
        {4, 32, false}, {4, 32, true}, {4, 64, false}, {4, 64, true},
    };
    int bad = 0;
    const int m_rows = 77;  // intentionally non-multiple of 32 to test tail handling
    const int k = 1152;
    const int n_tiles = (m_rows + Q::kTmacTileM - 1) / Q::kTmacTileM;

    std::vector<float> w((size_t) m_rows * k);
    for (float& v : w) v = nd(rng) * 0.25f;

    constexpr int kMaxToks = 5;
    std::vector<std::vector<float>> xs(kMaxToks, std::vector<float>((size_t) k));
    for (int t = 0; t < kMaxToks; ++t) {
        for (float& v : xs[t]) v = nd(rng);
        xs[t][(size_t) (t * 37 + 5)] *= 6.0f;
    }

    // Exact FP32 reference y = W * x.
    std::vector<std::vector<float>> y_fp32(kMaxToks, std::vector<float>((size_t) m_rows, 0.f));
    for (int t = 0; t < kMaxToks; ++t) {
        for (int r = 0; r < m_rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < k; ++c) acc += (double) w[(size_t) r * k + c] * xs[t][(size_t) c];
            y_fp32[t][(size_t) r] = (float) acc;
        }
    }

    for (const Q::TmacFormat& fmt : fmts) {
        std::vector<uint8_t> packed(Q::tmac_packed_bytes(m_rows, k, fmt));
        if (!Q::tmac_pack_floats(w.data(), m_rows, k, fmt, packed.data())) {
            std::printf("FAIL tmac_pack_floats B=%d G=%d aff=%d\n", fmt.bits, fmt.group_size, (int) fmt.has_bias);
            return 1;
        }
        const size_t tile_bytes = Q::tmac_tile_bytes(k, fmt);
        std::vector<std::vector<uint8_t>> luts(kMaxToks, std::vector<uint8_t>(Q::tmac_lut_bytes(k)));
        std::vector<std::vector<float>> scs(kMaxToks, std::vector<float>(Q::tmac_lut_blocks(k, fmt.group_size)));
        std::vector<std::vector<float>> xss(kMaxToks, std::vector<float>(Q::tmac_lut_blocks(k, fmt.group_size)));
        const uint8_t* lut_p[kMaxToks];
        const float* sc_p[kMaxToks];
        const float* xs_p[kMaxToks];
        for (int t = 0; t < kMaxToks; ++t) {
            Q::tmac_build_lut(xs[t].data(), k, fmt.group_size, luts[t].data(), scs[t].data(), xss[t].data(),
                              Q::TmacIsa::Scalar);
            lut_p[t] = luts[t].data();
            sc_p[t] = scs[t].data();
            xs_p[t] = xss[t].data();
        }

        for (int nt : {1, 2, 3, 5}) {
            std::vector<std::vector<float>> y_ref((size_t) nt, std::vector<float>((size_t) m_rows, 0.f));
            for (int tile = 0; tile < n_tiles; ++tile) {
                float buf[kMaxToks][Q::kTmacTileM];
                float* bp[kMaxToks];
                for (int t = 0; t < nt; ++t) bp[t] = buf[t];
                Q::tmac_gemv_tile(packed.data() + (size_t) tile * tile_bytes, k, fmt, lut_p, sc_p, xs_p, nt, bp,
                                  Q::TmacIsa::Scalar);
                const int r0 = tile * Q::kTmacTileM;
                const int nr = std::min(Q::kTmacTileM, m_rows - r0);
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < nr; ++r) y_ref[(size_t) t][(size_t) (r0 + r)] = buf[t][r];
            }

            if (nt == 1) {
                const double cos = vec_cos(y_fp32[0], y_ref[0]);
                const double min_cos = fmt.bits == 2 ? 0.92 : (fmt.bits == 3 ? 0.97 : 0.99);
                if (cos < min_cos) {
                    std::printf("FAIL accuracy B=%d G=%d aff=%d cos=%.5f < %.3f\n", fmt.bits, fmt.group_size,
                                (int) fmt.has_bias, cos, min_cos);
                    ++bad;
                }
            }

            for (Q::TmacIsa isa : isas) {
                if (!Q::tmac_isa_ok(isa)) continue;
                std::vector<std::vector<float>> y_isa((size_t) nt, std::vector<float>((size_t) m_rows, 0.f));
                for (int tile = 0; tile < n_tiles; ++tile) {
                    float buf[kMaxToks][Q::kTmacTileM];
                    float* bp[kMaxToks];
                    for (int t = 0; t < nt; ++t) bp[t] = buf[t];
                    Q::tmac_gemv_tile(packed.data() + (size_t) tile * tile_bytes, k, fmt, lut_p, sc_p, xs_p, nt, bp,
                                      isa);
                    const int r0 = tile * Q::kTmacTileM;
                    const int nr = std::min(Q::kTmacTileM, m_rows - r0);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < nr; ++r) y_isa[(size_t) t][(size_t) (r0 + r)] = buf[t][r];
                }
                double max_rel = 0.0;
                for (int t = 0; t < nt; ++t) max_rel = std::max(max_rel, vec_rel_l2(y_ref[(size_t) t], y_isa[(size_t) t]));
                if (max_rel > 1e-5) {
                    std::printf("FAIL parity isa=%s B=%d G=%d aff=%d nt=%d rel_l2=%.6g\n", Q::tmac_isa_name(isa),
                                fmt.bits, fmt.group_size, (int) fmt.has_bias, nt, max_rel);
                    ++bad;
                }
            }
        }
    }
    return bad;
}

int test_gguf_types_packing(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const Q::Type types[] = {
        Q::Type::Q2_0, Q::Type::IQ1_S, Q::Type::IQ2_XXS, Q::Type::IQ2_XS, Q::Type::IQ2_S,
        Q::Type::IQ3_XXS, Q::Type::IQ3_S, Q::Type::Q3_K, Q::Type::NVFP4, Q::Type::IQ4_NL, Q::Type::Q4_K,
    };
    const int m = 64, k = 1024;
    std::vector<float> x((size_t) k);
    for (float& v : x) v = nd(rng);
    int bad = 0;

    for (Q::Type t : types) {
        const Q::TypeInfo* ti = Q::type_info((int) t);
        const size_t rb = Q::row_bytes((int) t, k);
        std::vector<uint8_t> raw((size_t) m * rb);
        if (!fill_gguf_blocks(t, raw, m * (k / ti->blck), rng)) continue;

        std::vector<float> wf((size_t) m * k);
        for (int r = 0; r < m; ++r) Q::dequant_row(t, raw.data() + (size_t) r * rb, wf.data() + (size_t) r * k, k);
        std::vector<float> y_exact((size_t) m, 0.f);
        for (int r = 0; r < m; ++r) {
            double acc = 0.0;
            for (int c = 0; c < k; ++c) acc += (double) wf[(size_t) r * k + c] * x[(size_t) c];
            y_exact[(size_t) r] = (float) acc;
        }

        for (bool force_q2 : {false, true}) {
            const Q::TmacFormat fmt = Q::tmac_format_for(t, force_q2);
            std::vector<uint8_t> packed(Q::tmac_packed_bytes(m, k, fmt));
            if (!Q::tmac_pack_matrix(t, raw.data(), rb, m, k, fmt, packed.data())) {
                std::printf("FAIL pack_matrix %s force_q2=%d\n", ti->name, (int) force_q2);
                ++bad;
                continue;
            }
            std::vector<uint8_t> lut(Q::tmac_lut_bytes(k));
            std::vector<float> sc(Q::tmac_lut_blocks(k, fmt.group_size));
            std::vector<float> xs(Q::tmac_lut_blocks(k, fmt.group_size));
            Q::tmac_build_lut(x.data(), k, fmt.group_size, lut.data(), sc.data(), xs.data());

            std::vector<float> y_lut((size_t) m, 0.f);
            const size_t tb = Q::tmac_tile_bytes(k, fmt);
            const uint8_t* lp = lut.data();
            const float* sp = sc.data();
            const float* xp = xs.data();
            for (int tile = 0; tile < m / Q::kTmacTileM; ++tile) {
                float* op = y_lut.data() + tile * Q::kTmacTileM;
                Q::tmac_gemv_tile(packed.data() + (size_t) tile * tb, k, fmt, &lp, &sp, &xp, 1, &op);
            }
            const double cos = vec_cos(y_exact, y_lut);
            const double rel = vec_rel_l2(y_exact, y_lut);
            std::printf("  %-8s mode=%-6s fmt=B%d/G%d/%s cos=%.6f rel_l2=%.5f\n", ti->name,
                        force_q2 ? "q2" : "native", fmt.bits, fmt.group_size, fmt.has_bias ? "aff" : "sym", cos, rel);
            // Exact types (Q2_0, IQ1_S) must stay near-exact (only int8 LUT rounding ~0.01).
            const double min_cos = (t == Q::Type::Q2_0 || t == Q::Type::IQ1_S) ? 0.999 : (fmt.bits == 2 ? 0.90 : 0.97);
            if (cos < min_cos) {
                std::printf("FAIL accuracy %s mode=%s cos=%.6f < %.3f\n", ti->name, force_q2 ? "q2" : "native", cos,
                            min_cos);
                ++bad;
            }
        }
    }
    return bad;
}

}  // namespace

int main() {
    std::printf("tmac_test: best_isa=%s (avx2=%d avx512bw=%d avx512vbmi=%d neon=%d)\n",
                Q::tmac_isa_name(Q::tmac_best_isa()), (int) Q::tmac_isa_ok(Q::TmacIsa::Avx2),
                (int) Q::tmac_isa_ok(Q::TmacIsa::Avx512Bw), (int) Q::tmac_isa_ok(Q::TmacIsa::Avx512Vbmi),
                (int) Q::tmac_isa_ok(Q::TmacIsa::Neon));
    std::mt19937 rng(0x746d6163u);
    int bad = 0;
    bad += test_lut_parity(rng);
    bad += test_kernel_isa_parity(rng);
    bad += test_gguf_types_packing(rng);
    std::printf("tmac_test: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}

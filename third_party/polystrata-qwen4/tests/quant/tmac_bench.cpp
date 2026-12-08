// tests/quant/tmac_bench.cpp - Stage 1 CPU cold-expert microbenchmark.
//
// Benchmarks full MoE expert execution (gate + up + SwiGLU + down) on Inkling-2-Mini geometry
// (n_embd = 2304, n_ff = 1152) streaming from DRAM (cold pool > LLC) across:
//   - Baseline: native PolyStrata cpu_experts (dot_avx2 / dot_avx512 / dot_x4)
//   - Path A:   T-MAC bit-plane vpshufb/vpermb LUT at native bit tier
//   - Path B:   T-MAC 2-bit bit-plane vpshufb/vpermb LUT (cold-q2-lut)
// Controlled via --threads N, --experts-per-call E, --pool-mb M, --reps R, and env STRATA_FORCE_ISA / STRATA_TMAC_ISA.
#include "cpu_experts.hpp"

#include "strata/quant/isa.hpp"
#include "strata/quant/tmac.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;
namespace P = strata::poly;

namespace {

uint16_t rand_half(std::mt19937& rng) {
    return (uint16_t) (((rng() & 1u) << 15) | ((10u + rng() % 5u) << 10) | (rng() & 0x3ffu));
}

void fill_blocks(Q::Type t, std::vector<uint8_t>& buf, int total_blocks, std::mt19937& rng) {
    for (uint8_t& b : buf) b = (uint8_t) rng();
    const Q::TypeInfo* ti = Q::type_info((int) t);
    for (int i = 0; i < total_blocks; ++i) {
        uint8_t* p = buf.data() + (size_t) i * ti->bytes;
        auto put_h = [&](size_t off) {
            const uint16_t h = rand_half(rng);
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
            for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (52 + (rng() % 32));
            break;
        case Q::Type::MXFP4:
            p[0] = (uint8_t) (118 + (rng() % 14));
            break;
        default:
            break;
        }
    }
}

struct CaseDef {
    const char* label;
    Q::Type gu_type;
    Q::Type d_type;
};

}  // namespace

int main(int argc, char** argv) {
    int n_embd = 2304;
    int n_ff = 1152;
    int threads = 8;
    int exps_per_call = 4;  // typical cold experts hit per layer-run at 8 GB VRAM
    int pool_mb = 192;      // > LLC so every call streams cold weights from DRAM
    int reps = 7;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--experts") && i + 1 < argc) exps_per_call = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pool-mb") && i + 1 < argc) pool_mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--embd") && i + 1 < argc) n_embd = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ff") && i + 1 < argc) n_ff = std::atoi(argv[++i]);
    }

    P::Workers workers(threads);
    std::mt19937 rng(20261127u);
    std::normal_distribution<float> nd(0.f, 1.f);

    std::vector<float> x((size_t) n_embd), out((size_t) n_embd);
    for (float& v : x) v = nd(rng);

    const CaseDef cases[] = {
        {"NVFP4/NVFP4 (UD-Q3 loop)", Q::Type::NVFP4, Q::Type::NVFP4},
        {"IQ3_XXS/NVFP4 (UD-Q3)", Q::Type::IQ3_XXS, Q::Type::NVFP4},
        {"IQ3_S/IQ4_NL (UD-Q3)", Q::Type::IQ3_S, Q::Type::IQ4_NL},
        {"Q3_K/NVFP4 (UD-Q3)", Q::Type::Q3_K, Q::Type::NVFP4},
        {"IQ2_S/Q2_0 (UD-Q2)", Q::Type::IQ2_S, Q::Type::Q2_0},
        {"IQ2_XXS/NVFP4 (UD-Q2)", Q::Type::IQ2_XXS, Q::Type::NVFP4},
        {"IQ1_S/Q2_0 (UD-Q2)", Q::Type::IQ1_S, Q::Type::Q2_0},
    };

    std::printf("tmac_bench: shape=(embd=%d, ff=%d) threads=%d exps/call=%d pool=%dMB reps=%d dot_isa=%s tmac_isa=%s\n",
                n_embd, n_ff, threads, exps_per_call, pool_mb, reps, Q::isa_name(Q::best_isa()),
                Q::tmac_isa_name(Q::tmac_best_isa()));
    std::printf("%-26s | %9s %7s | %9s %7s %6s | %9s %7s %6s | %8s\n", "Layer Pair", "Base us", "GB/s",
                "PathA us", "GB/s", "SpdA", "PathB us", "GB/s", "SpdB", "B/Base%");

    volatile float sink = 0.f;
    for (const CaseDef& c : cases) {
        const size_t gu_row = Q::row_bytes((int) c.gu_type, n_embd);
        const size_t d_row = Q::row_bytes((int) c.d_type, n_ff);
        const size_t g_bytes = (size_t) n_ff * gu_row;
        const size_t d_bytes = (size_t) n_embd * d_row;
        const size_t raw_exp_bytes = 2 * g_bytes + d_bytes;

        const int n_pool = std::max(exps_per_call * 4, (int) (((size_t) pool_mb << 20) / raw_exp_bytes));
        const int calls_per_rep = n_pool / exps_per_call;
        const int actual_pool = calls_per_rep * exps_per_call;

        const Q::TmacFormat fmtA_gu = Q::tmac_format_for(c.gu_type, false);
        const Q::TmacFormat fmtA_d = Q::tmac_format_for(c.d_type, false);
        const Q::TmacFormat fmtB_gu = Q::tmac_format_for(c.gu_type, true);
        const Q::TmacFormat fmtB_d = Q::tmac_format_for(c.d_type, true);

        const size_t pA_g = Q::tmac_packed_bytes(n_ff, n_embd, fmtA_gu);
        const size_t pA_d = Q::tmac_packed_bytes(n_embd, n_ff, fmtA_d);
        const size_t pA_exp = 2 * pA_g + pA_d;

        const size_t pB_g = Q::tmac_packed_bytes(n_ff, n_embd, fmtB_gu);
        const size_t pB_d = Q::tmac_packed_bytes(n_embd, n_ff, fmtB_d);
        const size_t pB_exp = 2 * pB_g + pB_d;

        // Build one template expert and replicate across the DRAM streaming pool (fast setup, true DRAM misses).
        std::vector<uint8_t> one_g(g_bytes), one_u(g_bytes), one_d(d_bytes);
        const Q::TypeInfo* tgi = Q::type_info((int) c.gu_type);
        const Q::TypeInfo* tdi = Q::type_info((int) c.d_type);
        fill_blocks(c.gu_type, one_g, n_ff * (n_embd / tgi->blck), rng);
        fill_blocks(c.gu_type, one_u, n_ff * (n_embd / tgi->blck), rng);
        fill_blocks(c.d_type, one_d, n_embd * (n_ff / tdi->blck), rng);

        std::vector<uint8_t> one_pA(pA_exp), one_pB(pB_exp);
        Q::tmac_pack_matrix(c.gu_type, one_g.data(), gu_row, n_ff, n_embd, fmtA_gu, one_pA.data());
        Q::tmac_pack_matrix(c.gu_type, one_u.data(), gu_row, n_ff, n_embd, fmtA_gu, one_pA.data() + pA_g);
        Q::tmac_pack_matrix(c.d_type, one_d.data(), d_row, n_embd, n_ff, fmtA_d, one_pA.data() + 2 * pA_g);

        Q::tmac_pack_matrix(c.gu_type, one_g.data(), gu_row, n_ff, n_embd, fmtB_gu, one_pB.data());
        Q::tmac_pack_matrix(c.gu_type, one_u.data(), gu_row, n_ff, n_embd, fmtB_gu, one_pB.data() + pB_g);
        Q::tmac_pack_matrix(c.d_type, one_d.data(), d_row, n_embd, n_ff, fmtB_d, one_pB.data() + 2 * pB_g);

        std::vector<uint8_t> raw_pool((size_t) actual_pool * raw_exp_bytes);
        std::vector<uint8_t> pA_pool((size_t) actual_pool * pA_exp);
        std::vector<uint8_t> pB_pool((size_t) actual_pool * pB_exp);
        for (int e = 0; e < actual_pool; ++e) {
            uint8_t* rp = raw_pool.data() + (size_t) e * raw_exp_bytes;
            std::memcpy(rp, one_g.data(), g_bytes);
            std::memcpy(rp + g_bytes, one_u.data(), g_bytes);
            std::memcpy(rp + 2 * g_bytes, one_d.data(), d_bytes);
            std::memcpy(pA_pool.data() + (size_t) e * pA_exp, one_pA.data(), pA_exp);
            std::memcpy(pB_pool.data() + (size_t) e * pB_exp, one_pB.data(), pB_exp);
        }

        auto bench_mode = [&](int mode) -> double {
            std::vector<P::CpuExpert> jobs((size_t) exps_per_call);
            using Clock = std::chrono::steady_clock;
            const auto t0 = Clock::now();
            for (int call = 0; call < calls_per_rep; ++call) {
                for (int j = 0; j < exps_per_call; ++j) {
                    const size_t idx = (size_t) (call * exps_per_call + j);
                    const uint8_t* rp = raw_pool.data() + idx * raw_exp_bytes;
                    P::CpuExpert ce{};
                    ce.gate = rp;
                    ce.up = rp + g_bytes;
                    ce.down = rp + 2 * g_bytes;
                    ce.weight = 1.0f / (float) exps_per_call;
                    ce.row = 0;
                    if (mode == 1) {
                        const uint8_t* lp = pA_pool.data() + idx * pA_exp;
                        ce.tmac_gate = lp;
                        ce.tmac_up = lp + pA_g;
                        ce.tmac_down = lp + 2 * pA_g;
                        ce.tmac_gu_fmt = fmtA_gu;
                        ce.tmac_u_fmt = fmtA_gu;
                        ce.tmac_d_fmt = fmtA_d;
                    } else if (mode == 2) {
                        const uint8_t* lp = pB_pool.data() + idx * pB_exp;
                        ce.tmac_gate = lp;
                        ce.tmac_up = lp + pB_g;
                        ce.tmac_down = lp + 2 * pB_g;
                        ce.tmac_gu_fmt = fmtB_gu;
                        ce.tmac_u_fmt = fmtB_gu;
                        ce.tmac_d_fmt = fmtB_d;
                    }
                    jobs[(size_t) j] = ce;
                }
                P::cpu_experts(workers, jobs.data(), exps_per_call, 1, (int) c.gu_type, (int) c.gu_type,
                               (int) c.d_type, n_embd, n_ff, x.data(), 1e9f, false, out.data());
                sink = sink + out[0];
            }
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            return sec * 1e6 / (double) actual_pool;  // us per expert
        };

        // Warmup 1 pass each, then interleaved A/B/C rounds for median.
        bench_mode(0);
        bench_mode(1);
        bench_mode(2);
        std::vector<double> t0v, t1v, t2v;
        for (int r = 0; r < reps; ++r) {
            t0v.push_back(bench_mode(0));
            t1v.push_back(bench_mode(1));
            t2v.push_back(bench_mode(2));
        }
        std::sort(t0v.begin(), t0v.end());
        std::sort(t1v.begin(), t1v.end());
        std::sort(t2v.begin(), t2v.end());
        const double us0 = t0v[reps / 2], us1 = t1v[reps / 2], us2 = t2v[reps / 2];
        const double gb0 = (double) raw_exp_bytes / (us0 * 1e3);
        const double gb1 = (double) pA_exp / (us1 * 1e3);
        const double gb2 = (double) pB_exp / (us2 * 1e3);
        std::printf("%-26s | %9.1f %7.1f | %9.1f %7.1f %5.2fx | %9.1f %7.1f %5.2fx | %7.1f%%\n", c.label, us0, gb0,
                    us1, gb1, us0 / us1, us2, gb2, us0 / us2, 100.0 * (double) pB_exp / (double) raw_exp_bytes);
    }
    return 0;
}

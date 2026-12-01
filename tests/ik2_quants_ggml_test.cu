// tests/ik2_quants_ggml_test.cu - strata-ik2's block decodes (src/ik2/ik2_kernels.cu) against ggml's own
// dequantize_row_* (ggml_get_type_traits(type)->to_float of the ggml this build links), for every type the engine
// decodes:
//   * random blocks (their FP16 / E8M0 scales kept finite): decode_host = ggml bit for bit, the device's F32 = the
//     host's bit for bit, the device's FP16 = the F32 rounded to nearest;
//   * with GGUF files as arguments, the same over real blocks: of every tensor of a decoded type, --mb megabytes
//     (default 4) at its start, its middle and its end.  Also printed per type: the largest |value| (an expert's values
//     are its true ones over its .scale: they must stay within FP16 for the prompt path's FP16 rows).
//   ik2_quants_ggml_test [--mb N] [file.gguf ...]
#include "../src/ik2/ik2_kernels.cuh"

#include "ggml.h"
#include "gguf.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace k = ik2::k;

namespace {

int g_fail = 0;
std::mt19937 rng(20261123);

#define CU(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            std::printf("CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);      \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

const int kTypes[] = {k::kQ8_0,   k::kQ4_K,  k::kQ5_K,   k::kQ6_K,  k::kIQ2_XXS, k::kIQ2_XS, k::kIQ3_XXS,
                      k::kIQ1_S,  k::kIQ1_M, k::kIQ4_NL, k::kIQ2_S, k::kIQ3_S, k::kIQ4_XS, k::kMXFP4,  k::kNVFP4,  k::kQ2_0};

struct Stat {
    size_t values = 0, host_bad = 0, dev_bad = 0, f16_bad = 0, f16_inf = 0;
    float max_abs = 0.0f;
};

// n values of `type` blocks: ggml's to_float against decode_host, decode_f32 and decode_f16
void check_blocks(int type, const uint8_t* raw, size_t n, Stat& st) {
    const size_t nb = n / k::block_values(type) * k::block_bytes(type);
    std::vector<float> want(n), got(n);
    ggml_get_type_traits((ggml_type) type)->to_float(raw, want.data(), (int64_t) n);
    k::decode_host(type, raw, n, got.data());
    uint8_t* dr = nullptr;
    float* d32 = nullptr;
    uint16_t* d16 = nullptr;
    CU(cudaMalloc(&dr, nb));
    CU(cudaMalloc(&d32, n * sizeof(float)));
    CU(cudaMalloc(&d16, n * sizeof(uint16_t)));
    CU(cudaMemcpy(dr, raw, nb, cudaMemcpyHostToDevice));
    k::decode_f32(type, dr, n, d32, 0);
    k::decode_f16(type, dr, n, d16, 0);
    CU(cudaDeviceSynchronize());
    std::vector<float> g32(n);
    std::vector<uint16_t> g16(n);
    CU(cudaMemcpy(g32.data(), d32, n * sizeof(float), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(g16.data(), d16, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    cudaFree(dr), cudaFree(d32), cudaFree(d16);
    st.values += n;
    for (size_t i = 0; i < n; ++i) {
        st.host_bad += std::memcmp(&want[i], &got[i], 4) != 0;
        st.dev_bad += std::memcmp(&want[i], &g32[i], 4) != 0;
        const uint16_t h = (uint16_t) __half_as_ushort(__float2half_rn(want[i]));
        st.f16_bad += h != g16[i] && ((h | g16[i]) & 0x7FFF) != 0;   // (NVFP4's code 8 is -0 in its fast decode)
        st.f16_inf += (h & 0x7FFF) == 0x7C00;
        st.max_abs = std::max(st.max_abs, std::fabs(want[i]));
    }
}

void report(const char* what, int type, const Stat& st) {
    const bool ok = !st.host_bad && !st.dev_bad && !st.f16_bad && !st.f16_inf && st.values;
    if (!ok) ++g_fail;
    std::printf("%s %-8s %-10s %11zu values: host != ggml %zu, device F32 != ggml %zu, device FP16 != rounded %zu, "
                "FP16 inf %zu, max |v| %g\n",
                ok ? "ok  " : "FAIL", ggml_type_name((ggml_type) type), what, st.values, st.host_bad, st.dev_bad,
                st.f16_bad, st.f16_inf, (double) st.max_abs);
}

void test_random() {
    for (int type : kTypes) {
        if (ggml_blck_size((ggml_type) type) != k::block_values(type) ||
            ggml_type_size((ggml_type) type) != k::block_bytes(type)) {
            ++g_fail;
            std::printf("FAIL %s: block of %d values / %zu bytes here, %lld / %zu in ggml\n",
                        ggml_type_name((ggml_type) type), k::block_values(type), k::block_bytes(type),
                        (long long) ggml_blck_size((ggml_type) type), ggml_type_size((ggml_type) type));
            continue;
        }
        const size_t bb = k::block_bytes(type), nblk = 4099, n = nblk * k::block_values(type);
        std::vector<uint8_t> raw(nblk * bb);
        for (auto& b : raw) b = (uint8_t) rng();
        for (size_t b = 0; b < nblk; ++b) {   // the scales: finite and moderate (random bits give inf / nan)
            uint8_t* blk = raw.data() + b * bb;
            auto fix = [&](size_t off) {
                uint16_t h = (uint16_t) (blk[off] | (blk[off + 1] << 8));
                h = (uint16_t) ((h & 0x83FF) | ((uint16_t) (8 + (h >> 10) % 8) << 10));
                blk[off] = (uint8_t) h, blk[off + 1] = (uint8_t) (h >> 8);
            };
            switch (type) {
                case k::kQ4_K: case k::kQ5_K: fix(0), fix(2); break;
                case k::kQ6_K: fix(208); break;
                case k::kMXFP4: blk[0] = (uint8_t) (b % 3 == 0 ? b % 2 : 112 + blk[0] % 24); break;   // (0, 1: denormal scales)
                case k::kNVFP4: break;
                case k::kIQ1_M: blk[55] = (uint8_t) ((blk[55] & 0x8F) | 0x20); break;   // (d's exponent, in the scales' top nibbles: 8 .. 11)
                default: fix(0);
            }
        }
        Stat st;
        check_blocks(type, raw.data(), n, st);
        report("random", type, st);
    }
}

void test_file(const char* path, size_t mb) {
    gguf_init_params ip{};
    ip.no_alloc = true;
    gguf_context* g = gguf_init_from_file(path, ip);
    FILE* f = std::fopen(path, "rb");
    if (!g || !f) {
        ++g_fail;
        std::printf("FAIL %s: not read\n", path);
        return;
    }
    std::printf("%s\n", path);
    std::map<int, Stat> stats;
    std::map<int, int> tensors;
    const size_t data0 = gguf_get_data_offset(g);
    std::vector<uint8_t> raw;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const int type = (int) gguf_get_tensor_type(g, i);
        if (!k::block_values(type)) continue;
        const size_t bb = k::block_bytes(type), bytes = gguf_get_tensor_size(g, i), nblk = bytes / bb;
        const size_t take = std::min(nblk, std::max<size_t>(1, (mb << 20) / bb));
        ++tensors[type];
        for (size_t at : {(size_t) 0, (nblk - take) / 2, nblk - take}) {
            raw.resize(take * bb);
            if (fseeko(f, (off_t) (data0 + gguf_get_tensor_offset(g, i) + at * bb), SEEK_SET) ||
                std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
                ++g_fail;
                std::printf("FAIL %s: short read\n", gguf_get_tensor_name(g, i));
                break;
            }
            check_blocks(type, raw.data(), take * k::block_values(type), stats[type]);
            if (take == nblk) break;
        }
    }
    for (const auto& kv : stats) {
        char what[32];
        std::snprintf(what, sizeof what, "%d tensors", tensors[kv.first]);
        report(what, kv.first, kv.second);
    }
    std::fclose(f);
    gguf_free(g);
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp p{};
    CU(cudaGetDeviceProperties(&p, 0));
    std::printf("ik2_quants_ggml_test on %s (sm_%d%d)\n", p.name, p.major, p.minor);
    test_random();
    size_t mb = 4;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mb") && i + 1 < argc) mb = (size_t) std::atoll(argv[++i]);
        else test_file(argv[i], mb);
    }
    std::printf(g_fail ? "FAILED: %d check(s)\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

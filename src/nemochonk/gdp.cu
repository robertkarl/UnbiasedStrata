// Compile the pinned implementation here so only its two public entry
// points need wrapping. All other ggml CUDA sources stay unchanged.
#define ggml_cuda_op_gated_delta_net chonk_original_gdn
#define ggml_cuda_op_gated_delta_net_fused_cache chonk_original_gdn_cache
#include "ggml-cuda/gated_delta_net.cu"
#undef ggml_cuda_op_gated_delta_net
#undef ggml_cuda_op_gated_delta_net_fused_cache
#include "ggml-impl.h"
#include "gdp.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context &, ggml_tensor *);
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context &, ggml_tensor *,
                                              ggml_cuda_gated_delta_net_fused_cache);

namespace {
// Require the actual NemoChonk padding graph, not just a matching tensor
// size. A generic GDN with three unrelated tokens needs every query.
static bool padded(const ggml_tensor * t, int side, int count) {
    while (t && t->op == GGML_OP_RESHAPE) t = t->src[0];
    if (!t || t->op != GGML_OP_PAD) return false;
    for (int i = 0; i < 9; ++i) {
        if (ggml_get_op_params_i32(t, i) != (i == side ? count : 0)) return false;
    }
    return true;
}

static bool decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * cache) {
    static const int lanes = [] {
        const char * mode = std::getenv("CHONK_GDP");
        if (mode && !std::strcmp(mode, "8")) return 8;
        if (mode && !std::strcmp(mode, "16")) return 16;
        if (mode && !std::strcmp(mode, "32")) return 32;
        return 0;
    }();
    if (!lanes) return false;
    if (dst->src[6] || ggml_get_op_params_i32(dst, 0) != 1 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dst)) return false;
    const float * x[6];
    for (int i = 0; i < 6; ++i) {
        const auto * t = dst->src[i];
        if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
        if (i < 5 && (t->ne[0] != (i < 3 ? 128 : 1) || t->ne[1] != 24 ||
                      t->ne[2] != 3 || t->ne[3] != 1)) return false;
        x[i] = static_cast<const float *>(t->data);
    }
    if (ggml_nelements(dst->src[5]) != 24*128*128) return false;
    if (!padded(dst->src[0], 4, 2) || !padded(dst->src[2], 1, 64) ||
        !padded(dst->src[3], 3, 2)) return false;
    auto * out = static_cast<float *>(dst->data);
    float * next = cache ? cache : out + 3*24*128;
    static const bool trace = std::getenv("CHONK_GDP_TRACE") != nullptr;
    if (trace) {
        static const int logged = std::fprintf(stderr, "NemoChonk GDP3 decode active (%d lanes)\n", lanes);
        (void) logged;
    }
    if (lanes == 8) {
        chonk::gdp3<64,8><<<192,64,0,ctx.stream()>>>(x[0], x[1], x[2], x[3], x[4], x[5], out, next);
    } else if (lanes == 16) {
        chonk::gdp3<64,16><<<384,64,0,ctx.stream()>>>(x[0], x[1], x[2], x[3], x[4], x[5], out, next);
    } else {
        chonk::gdp3<128,32><<<384,128,0,ctx.stream()>>>(x[0], x[1], x[2], x[3], x[4], x[5], out, next);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
} // namespace

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!decode(ctx, dst, nullptr)) chonk_original_gdn(ctx, dst);
}

void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache) {
    if (cache.in_dst[0] || !decode(ctx, dst, cache.data)) chonk_original_gdn_cache(ctx, dst, cache);
}

#pragma once
#include <cuda_runtime.h>

// One NemoChonk token expands into three delta-rule updates. V is padded
// from 64 to 128. The initially zero upper half stays zero by induction.
// A group of lanes computes one active column and clears its padded twin.
namespace chonk {
template<int lanes>
__device__ __forceinline__ float sum(float x) {
#pragma unroll
    for (int i = lanes/2; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i, lanes);
    return x;
}

template<int threads, int lanes = 8>
__global__ void gdp3(const float * q, const float * k, const float * v,
                     const float * g, const float * beta, const float * state,
                     float * out, float * next) {
    constexpr int width = 128;
    const int idx = blockIdx.x * threads + threadIdx.x;
    const int active = idx / lanes;
    const int column = (active / 64) * width + active % 64;
    const int lane = idx % lanes;
    const int head = column / width;
    const int offset = column * width + lane;
    float s[128/lanes];
#pragma unroll
    for (int i = 0; i < 128/lanes; ++i) s[i] = state[offset + lanes*i];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int h = t * 24 + head;
        const int base = h * width + lane;
        const int value = t * 24 * width + column;
        const float decay = t == 0 ? expf(g[h]) : 1.0f;
        float kv = 0;
#pragma unroll
        for (int i = 0; i < 128/lanes; ++i) kv += s[i] * k[base + lanes*i];
        const float delta = (v[value] - decay * sum<lanes>(kv)) * beta[h];
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 128/lanes; ++i) {
            s[i] = decay * s[i] + k[base + lanes*i] * delta;
            if (t == 2) dot += s[i] * q[base + lanes*i];
        }
        const float result = t == 2 ? sum<lanes>(dot) : 0.0f;
        if (lane == 0) {
            out[value] = result * (1.0f / sqrtf(128.0f));
            out[value+64] = 0;
        }
    }
#pragma unroll
    for (int i = 0; i < 128/lanes; ++i) {
        next[offset + lanes*i] = s[i];
        next[offset + lanes*i + 64*width] = 0;
    }
}
} // namespace chonk

// src/poly/qwen4_kv_nvfp4.hpp - native unrotated NVFP4-G16 KV cache codec & layout for Qwen4 (`--kv nvfp4`).
//
// Ported from upstream Niko1221/Strata#7983 (EscobozaEstrada) into strata-poly (`engine/src/poly/`):
// Qwen4-35B-A3B is quantization-aware trained for an unrotated NVFP4-G16 KV cache (E2M1 4-bit values with one
// unsigned E4M3FN scale per 16 values, dynamic scale = amax / 6.0f, zero Hadamard rotation overhead).
//
// Per-head layout (144 bytes/head at head_dim = 256, 576 bytes/cell across 2 KV heads x K+V):
//   [0            .. head_dim/2 - 1] : packed E2M1 nibbles (byte i: elem 2*i in [3:0], elem 2*i+1 in [7:4])
//   [head_dim/2   .. row_bytes - 1]  : head_dim/16 UE4M3 (non-negative fp8_e4m3fn, 0x00..0x7E) block scales
//
// At head_dim = 256, both packed codes (offset 0) and scales (offset 128) are 16-byte aligned for every row
// (144 % 16 == 0). Every finite E2M1 x UE4M3 product (1,016 magnitudes / 2,032 signed pairs) is mathematically
// exact (0.0 rounding error) in IEEE FP16.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

inline constexpr int kKvNvfp4Group = 16;

/// Bytes per KV head row: head_dim / 2 packed E2M1 bytes + head_dim / 16 UE4M3 scale bytes (144 for head_dim = 256).
inline constexpr size_t kv_nvfp4_bytes_per_head(int head_dim) {
    return (size_t) (head_dim / 2) + (size_t) (head_dim / kKvNvfp4Group);
}

/// Bytes per single-plane (K or V) row across all KV heads (288 for 2 KV heads x 256 dim; 576 B/cell for K + V).
inline constexpr size_t kv_nvfp4_bytes_per_row(int n_kv, int head_dim) {
    return (size_t) n_kv * kv_nvfp4_bytes_per_head(head_dim);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_POLY_NVFP4_HD __host__ __device__ __forceinline__
#else
#define STRATA_POLY_NVFP4_HD inline
#endif

/// Decode a 4-bit E2M1 nibble (bit 3 = sign, bits 2:0 = magnitude index 0..7) to exact float32.
STRATA_POLY_NVFP4_HD float kv_nvfp4_e2m1_to_f32(uint8_t nibble) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

/// Quantize a float (already divided by the sub-block scale) to 4-bit E2M1 with IEEE round-to-nearest-even midpoints.
/// Non-positive / NaN magnitudes map to code 0.
STRATA_POLY_NVFP4_HD uint8_t kv_nvfp4_f32_to_e2m1(float x) {
    const uint8_t sign = x < 0.0f ? 8u : 0u;
    const float a = x < 0.0f ? -x : x;
    uint8_t mag;
    if (!(a > 0.25f))    mag = 0u;   // tie 0.25 -> 0 (even); NaN -> 0
    else if (a < 0.75f)  mag = 1u;   // tie 0.75 -> 2 (even)
    else if (a <= 1.25f) mag = 2u;   // tie 1.25 -> 2 (even)
    else if (a < 1.75f)  mag = 3u;   // tie 1.75 -> 4 (even)
    else if (a <= 2.50f) mag = 4u;   // tie 2.50 -> 4 (even)
    else if (a < 3.50f)  mag = 5u;   // tie 3.50 -> 6 (even)
    else if (a <= 5.00f) mag = 6u;   // tie 5.00 -> 6 (even)
    else                 mag = 7u;
    return (uint8_t) (sign | mag);
}

/// Decode a non-negative E4M3FN byte (0x00..0x7E; 0x7F/negative -> 0) to exact float32.
STRATA_POLY_NVFP4_HD float kv_nvfp4_ue4m3_to_f32(uint8_t c) {
    if (c == 0u || c >= 0x7Fu) return 0.0f;
    if (c < 8u) return (float) c * (1.0f / 512.0f);
    const uint32_t bits = ((uint32_t) ((c >> 3) + 120u) << 23) | ((uint32_t) (c & 7u) << 20);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

/// Encode a non-negative float32 to E4M3FN (0x00..0x7E) using exact IEEE round-to-nearest-even, clamped to [0, 448].
STRATA_POLY_NVFP4_HD uint8_t kv_nvfp4_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const float v = x * 512.0f;
        int n = (int) v;
        const float f = v - (float) n;
        if (f > 0.5f || (f == 0.5f && (n & 1) != 0)) ++n;
        return (uint8_t) n;   // n == 8 yields 0x08 == 2^-6 (smallest normal)
    }
    uint32_t bits;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const uint32_t lsb = (bits >> 20) & 1u;
    const uint32_t rounded = bits + (0x7FFFFu + lsb);
    const uint32_t exp = ((rounded >> 23) & 0xFFu) - 120u;
    const uint32_t mant = (rounded >> 20) & 7u;
    const uint32_t code = (exp << 3) | mant;
    return (uint8_t) (code > 0x7Eu ? 0x7Eu : code);
}

#undef STRATA_POLY_NVFP4_HD

/// Host reference quantizer for one KV head (`head_dim` multiple of 16).
inline void kv_nvfp4_quantize_head_host(const float* x, int head_dim, uint8_t* out) {
    const int packed_bytes = head_dim / 2;
    const int n_groups = head_dim / kKvNvfp4Group;
    for (int g = 0; g < n_groups; ++g) {
        const float* xg = x + g * kKvNvfp4Group;
        float amax = 0.0f;
        for (int i = 0; i < kKvNvfp4Group; ++i) amax = std::fmax(amax, std::fabs(xg[i]));
        const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
        out[packed_bytes + g] = sc;
        const float sf = kv_nvfp4_ue4m3_to_f32(sc);
        const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        for (int i = 0; i < kKvNvfp4Group; i += 2) {
            const uint8_t q0 = kv_nvfp4_f32_to_e2m1(xg[i] * inv);
            const uint8_t q1 = kv_nvfp4_f32_to_e2m1(xg[i + 1] * inv);
            out[g * (kKvNvfp4Group / 2) + (i / 2)] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

/// Host reference dequantizer for one KV head (`head_dim` multiple of 16).
inline void kv_nvfp4_dequantize_head_host(const uint8_t* in, int head_dim, float* out) {
    const int packed_bytes = head_dim / 2;
    for (int i = 0; i < head_dim; ++i) {
        const uint8_t byte = in[i >> 1];
        const uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xFu);
        const float sf = kv_nvfp4_ue4m3_to_f32(in[packed_bytes + (i >> 4)]);
        out[i] = kv_nvfp4_e2m1_to_f32(nib) * sf;
    }
}

}  // namespace strata::poly

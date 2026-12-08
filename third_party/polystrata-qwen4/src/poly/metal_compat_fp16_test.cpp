// src/poly/metal_compat_fp16_test.cpp - host-side IEEE 754 binary16 conversion tests for
// engine/metal/include/metal_compat/cuda_fp16.h (PR #453).
#include "metal_compat/cuda_fp16.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

float u32_to_f32(uint32_t u) {
    float f = 0.f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

uint16_t check_case(uint32_t f32_bits, uint16_t want) {
    const float f = u32_to_f32(f32_bits);
    const uint16_t got = strata_f32_to_f16_bits(f);
    if (got != want) {
        std::fprintf(stderr, "FAIL f32=0x%08x (%g): got f16=0x%04x, want 0x%04x\n",
                     f32_bits, (double) f, got, want);
        ++failed;
    }
    return got;
}

void test_ieee754_boundaries() {
    // Exact zeros (positive and negative)
    check_case(0x00000000u, 0x0000u);   // +0.0
    check_case(0x80000000u, 0x8000u);   // -0.0

    // Subnormal underflow and tie-to-even at 2^-25 (half of min subnormal 2^-24)
    check_case(0x32ffffffu, 0x0000u);   // < 2^-25 -> +0
    check_case(0xb2ffffffu, 0x8000u);   // > -2^-25 -> -0
    check_case(0x33000000u, 0x0000u);   // exact 2^-25 -> ties to even 0x0000
    check_case(0xb3000000u, 0x8000u);   // exact -2^-25 -> ties to even 0x8000
    check_case(0x33000001u, 0x0001u);   // 2^-25 + ulp -> rounds up to min subnormal 0x0001
    check_case(0xb3000001u, 0x8001u);   // -(2^-25 + ulp) -> -min subnormal 0x8001
    check_case(0x33800000u, 0x0001u);   // exact 2^-24 -> min subnormal 0x0001

    // Subnormal tie-to-even between 0x0001 (odd) and 0x0002 (even): 1.5 * 2^-24 = 0x33c00000
    check_case(0x33bfffffu, 0x0001u);
    check_case(0x33c00000u, 0x0002u);   // tie to even -> 0x0002
    // Between 0x0002 (even) and 0x0003 (odd): 2.5 * 2^-24 = 0x34200000
    check_case(0x34200000u, 0x0002u);   // tie to even -> 0x0002
    check_case(0x34200001u, 0x0003u);

    // Max subnormal (0x03ff = 1023 * 2^-24) <-> min normal (0x0400 = 2^-14)
    check_case(0x387fc000u, 0x03ffu);   // exact 1023 * 2^-24
    check_case(0x387fdfffu, 0x03ffu);   // just below tie -> 0x03ff
    check_case(0x387fe000u, 0x0400u);   // exact tie 1023.5 * 2^-24 -> rounds to even min normal 0x0400
    check_case(0x38800000u, 0x0400u);   // exact 2^-14 -> min normal 0x0400
    check_case(0xb8800000u, 0x8400u);   // exact -2^-14 -> -min normal 0x8400

    // Common normal values (regression: pre-PR #453 returned 0x7c00 for 1.0f!)
    check_case(0x3f000000u, 0x3800u);   // +0.5
    check_case(0x3f800000u, 0x3c00u);   // +1.0
    check_case(0xbf800000u, 0xbc00u);   // -1.0
    check_case(0x40000000u, 0x4000u);   // +2.0
    check_case(0xc0000000u, 0xc000u);   // -2.0
    check_case(0x3f801000u, 0x3c00u);   // 1.0 + 0.5 ulp_f16 -> ties to even 0x3c00
    check_case(0x3f801001u, 0x3c01u);   // 1.0 + 0.5 ulp_f16 + eps -> 0x3c01
    check_case(0x3f803000u, 0x3c02u);   // 1.0 + 1.5 ulp_f16 -> ties to even 0x3c02

    // Overflow boundary at 65504 (max finite 0x7bff) and 65520 (tie -> +inf 0x7c00)
    check_case(0x477fe000u, 0x7bffu);   // exact 65504.0
    check_case(0x477fefffu, 0x7bffu);   // just below 65520 -> 0x7bff
    check_case(0x477ff000u, 0x7c00u);   // exact 65520.0 -> ties to even +inf
    check_case(0xc77ff000u, 0xfc00u);   // exact -65520.0 -> ties to even -inf
    check_case(0x7f7fffffu, 0x7c00u);   // FLT_MAX -> +inf

    // Infinities and NaNs
    check_case(0x7f800000u, 0x7c00u);   // +inf
    check_case(0xff800000u, 0xfc00u);   // -inf
    check_case(0x7fc00000u, 0x7e00u);   // +qNaN
    check_case(0x7f800001u, 0x7e00u);   // +sNaN
    check_case(0xffc00000u, 0xfe00u);   // -qNaN
    check_case(0xff800001u, 0xfe00u);   // -sNaN
}

void test_all_65536_f16_roundtrip_and_wrappers() {
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t bits = (uint16_t) h;
        const float f = strata_f16_bits_to_f32(bits);
        const uint16_t rt = strata_f32_to_f16_bits(f);
        const bool is_nan = ((bits & 0x7c00u) == 0x7c00u) && ((bits & 0x03ffu) != 0u);
        if (is_nan) {
            CHECK(((rt & 0x7c00u) == 0x7c00u) && ((rt & 0x03ffu) != 0u));
        } else {
            CHECK(rt == bits);
        }
    }

    const __half h1 = __float2half(1.0f);
    const __half h2 = __float2half_rn(-2.5f);
    CHECK(__half_as_ushort(h1) == 0x3c00u);
    CHECK(__half_as_ushort(h2) == 0xc100u);
    CHECK(__half2float(h1) == 1.0f);
    CHECK(__half2float(h2) == -2.5f);

    const __half2 h12 = __floats2half2_rn(1.0f, -2.5f);
    const float2 f12 = __half22float2(h12);
    CHECK(f12.x == 1.0f && f12.y == -2.5f);
}

}  // namespace

int main() {
    test_ieee754_boundaries();
    test_all_65536_f16_roundtrip_and_wrappers();

    if (failed) {
        std::fprintf(stderr, "poly_metal_compat_fp16_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("poly_metal_compat_fp16_test: OK\n");
    return 0;
}

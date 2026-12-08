// src/quant/x86/x86_nvfp4_x4.inc - (PolyStrata) four NVFP4 weight rows against one Q8_0 activation row, included by
// dot_avx2.cpp (maddubs + madd) and dot_avxvnni.cpp (VPDPBUSD).  Each row's result has the bits of dot_nvfp4_q8_0
// (x86_dots.inc, ggml's AVX2 branch) of the same tier:
//  - the one-row kernel multiplies [values 0-15 | 16-31] of each Q8_0 activation block by the codes in that order
//    (the 16-value sub-block s is qs[8s..8s+7], low nibbles first).  Here a block's 32 code bytes come in one load,
//    their 64-bit quarters go to [0 2 1 3], and one 64-bit unpack of the low and the high nibbles gives that order for
//    sub-blocks 0 and 1, the other for 2 and 3: the same int32 sums of four products in the same lanes.
//  - ggml takes |w| and puts w's sign on the activation; here |w| comes from a table of magnitudes and the sign from
//    the code's bit 3 (kvalues_fp4 is sign and magnitude), so the products and their sums are the same.
//  - the scales are the one-row kernel's float products (ue4m3 * the activation block's scale), and go into its fmadd
//    chain, sub-blocks 0-1 then 2-3.  (Decoding the four rows' scales by vector arithmetic instead gave the same bits
//    and was slower.)
//  - the activation blocks and their scales are loaded once for the four rows.
// Used by the tier whose one-row kernel it mirrors (cpu_experts' rows_of(): x4->isa == dot->isa); poly_cpu_x4_test
// checks the bits.

static inline __m256i nvfp4_x4_quads(const __m256i ax, const __m256i sy) {
#if defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
#endif
}

void dot_nvfp4_q8_0_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes,
                       const void* STRATA_RESTRICT vy) {
    assert(n % QK_NVFP4 == 0);
    const int nb = n / QK_NVFP4;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;
    const block_nvfp4* rows[4];
    for (int r = 0; r < 4; ++r) rows[r] = (const block_nvfp4*) ((const uint8_t*) w_base + (size_t) r * row_bytes);
    static const int8_t kAbsFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};
    const __m256i abs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kAbsFp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i k78 = _mm256_set1_epi8(0x78);   // code + 0x78: negative exactly where bit 3 (the sign) is set
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256i idx01 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), idx23 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i y01 = _mm256_loadu_si256((const __m256i*) y[2 * ib].qs);
        const __m256i y23 = _mm256_loadu_si256((const __m256i*) y[2 * ib + 1].qs);
        const float dy0 = h2f(y[2 * ib].d), dy1 = h2f(y[2 * ib + 1].d);
        const __m128 dy = _mm_setr_ps(dy0, dy0, dy1, dy1);
        for (int r = 0; r < 4; ++r) {
            const block_nvfp4& b = rows[r][ib];
            const __m256i q = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*) b.qs), 0xd8);
            const __m256i lo = _mm256_and_si256(q, m4b);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
            const __m256i c01 = _mm256_unpacklo_epi64(lo, hi);
            const __m256i c23 = _mm256_unpackhi_epi64(lo, hi);
            const __m256i i01 = nvfp4_x4_quads(_mm256_shuffle_epi8(abs256, c01), _mm256_sign_epi8(y01, _mm256_add_epi8(c01, k78)));
            const __m256i i23 = nvfp4_x4_quads(_mm256_shuffle_epi8(abs256, c23), _mm256_sign_epi8(y23, _mm256_add_epi8(c23, k78)));
            const __m256 s8 = _mm256_castps128_ps256(_mm_mul_ps(_mm_setr_ps(ue4m3_to_fp32(b.d[0]), ue4m3_to_fp32(b.d[1]),
                                                                            ue4m3_to_fp32(b.d[2]), ue4m3_to_fp32(b.d[3])), dy));
            const __m256 s01 = _mm256_permutevar8x32_ps(s8, idx01);
            const __m256 s23 = _mm256_permutevar8x32_ps(s8, idx23);
            acc[r] = _mm256_fmadd_ps(s01, _mm256_cvtepi32_ps(i01), acc[r]);
            acc[r] = _mm256_fmadd_ps(s23, _mm256_cvtepi32_ps(i23), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

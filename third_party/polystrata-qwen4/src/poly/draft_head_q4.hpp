// src/poly/draft_head_q4.hpp - opt-in curated draft vocabulary loader and 4-bit (Q4_0) draft LM head kernels.
//
// Both features are strictly opt-in (default OFF) and leave the target model's resident `output.weight` untouched so
// target verification remains 100% lossless:
//   1. Curated draft vocabulary (`--draft-vocab-file PATH` / `STRATA_QWEN4_DRAFT_VOCAB_FILE`): reads a raw little-endian
//      int32 token-id list (e.g. `terminal/data/draft_vocab.bin`, 106,299 EN+CJK tokens) and validates range/uniqueness.
//   2. 4-bit quantized draft LM head (`--draft-head-q4` / `STRATA_QWEN4_DRAFT_HEAD_Q4=1`, CUDA & HIP): packs selected
//      rows (curated vocab or prefix) directly from the target head on GPU into planar ggml Q4_0 (16-byte nibble blocks
//      + FP16 scales, 1,152 B/row at N=2048) and scores 1..8 columns per launch via bank-conflict-free dp4a GEMV.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace strata::poly {

/// Returns true when `gguf_type` is supported by `q4_draft_head_pack()` GPU dequantization:
/// F32 (0), F16 (1), Q4_0 (2), Q5_0 (6), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_NL (20), IQ4_XS (23), BF16 (30).
inline bool q4_draft_head_type_supported(uint32_t gguf_type) noexcept {
    switch (gguf_type) {
    case 0u:
    case 1u:
    case 2u:
    case 6u:
    case 8u:
    case 12u:
    case 13u:
    case 14u:
    case 20u:
    case 23u:
    case 30u:
        return true;
    default:
        return false;
    }
}

/// Minimum block-size alignment of `n_in` required by `q4_draft_head_pack()` for `gguf_type`.
inline int q4_draft_head_type_align(uint32_t gguf_type) noexcept {
    switch (gguf_type) {
    case 12u:
    case 13u:
    case 14u:
    case 23u:
        return 256;
    default:
        return 32;
    }
}

/// Loads and strictly validates a raw little-endian int32 draft vocabulary file (such as `terminal/data/draft_vocab.bin`).
/// Fails with a descriptive message in `err` when the file is missing, empty, misaligned, contains out-of-range IDs,
/// or contains duplicate token IDs.
inline bool load_draft_vocab_file(const std::string& path, int64_t n_vocab, std::vector<int32_t>& out,
                                  std::string& err) {
    out.clear();
    if (path.empty()) {
        err = "draft vocab file path is empty";
        return false;
    }
    if (n_vocab <= 0) {
        err = "invalid model vocabulary size " + std::to_string(n_vocab);
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open draft vocabulary file '" + path + "'";
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0) {
        err = "draft vocabulary file '" + path + "' is empty";
        return false;
    }
    if ((sz % 4) != 0) {
        err = "draft vocabulary file '" + path + "' has size " + std::to_string((long long) sz) +
              " bytes (must be a non-empty multiple of 4)";
        return false;
    }
    const int64_t count = (int64_t) (sz / 4);
    if (count > n_vocab) {
        err = "draft vocabulary file '" + path + "' has " + std::to_string(count) +
              " entries, exceeding model vocabulary size " + std::to_string(n_vocab);
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t) sz);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        err = "failed reading draft vocabulary file '" + path + "'";
        return false;
    }
    std::vector<int32_t> ids((size_t) count);
    std::vector<uint8_t> seen((size_t) n_vocab, 0u);
    for (int64_t i = 0; i < count; ++i) {
        const size_t o = (size_t) i * 4u;
        const uint32_t u = (uint32_t) raw[o] | ((uint32_t) raw[o + 1] << 8) | ((uint32_t) raw[o + 2] << 16) |
                           ((uint32_t) raw[o + 3] << 24);
        const int32_t id = static_cast<int32_t>(u);
        if (id < 0 || (int64_t) id >= n_vocab) {
            err = "draft vocabulary file '" + path + "' contains out-of-range token id " + std::to_string(id) +
                  " at index " + std::to_string(i) + " (vocab size " + std::to_string(n_vocab) + ")";
            return false;
        }
        if (seen[(size_t) id]) {
            err = "draft vocabulary file '" + path + "' contains duplicate token id " + std::to_string(id) +
                  " at index " + std::to_string(i);
            return false;
        }
        seen[(size_t) id] = 1u;
        ids[(size_t) i] = id;
    }
    out = std::move(ids);
    return true;
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

/// Bytes required for planar Q4_0 draft head of `n_rows` rows of `n_in` elements (`n_in % 32 == 0`).
size_t q4_draft_head_bytes(int n_in, int64_t n_rows);

/// Bytes required for planar Q8_0 activation scratch of up to `max_cols` columns of `n_in` elements.
size_t q4_draft_head_act_bytes(int n_in, int max_cols);

/// Packs `out_rows` rows directly from device `head_src` (in GGUF format `src_type`, `[src_rows, n_in]`) into planar
/// ggml Q4_0 at `dst_q4`. When `vocab_dev != nullptr`, row `r` is gathered from `head_src[vocab_dev[r]]`; otherwise
/// contiguous prefix row `r` (`0 .. out_rows - 1`) is packed. Zero intermediate full-precision gather allocation.
void q4_draft_head_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                        const int32_t* vocab_dev, int64_t out_rows, void* dst_q4, void* stream);

/// Multiplies planar Q4_0 draft head `q4_head` (`[n_rows, n_in]`) by `ncols` (`>= 1`) FP32 input rows `x[ncols][n_in]`,
/// writing `y[ncols][n_rows]` multiplied by `scale`. Uses `act_buf` (sized by `q4_draft_head_act_bytes(n_in, ncols)`).
void q4_draft_head_gemv(const void* q4_head, const float* x, void* act_buf, float* y, int n_in, int64_t n_rows,
                        int ncols, float scale, void* stream);

/// Gathers `out_rows` raw rows of `row_bytes` bytes each from `src` indexed by `vocab_dev[0..out_rows-1]` into `dst`.
void q4_draft_head_gather_rows(const void* src, int64_t row_bytes, const int32_t* vocab_dev, int64_t out_rows,
                               void* dst, void* stream);

/// Argmax + softmax probability over `logits[0..n-1]`, writing the remapped token id (`vocab_dev ? vocab_dev[at] : at`)
/// and probability into `*out` (which may be mapped host memory).
void q4_likeliest_remap(const float* logits, int n, const int32_t* vocab_dev, Likeliest* out, void* stream);

#endif  // !STRATA_GPU_METAL && !STRATA_GPU_SYCL

}  // namespace strata::poly

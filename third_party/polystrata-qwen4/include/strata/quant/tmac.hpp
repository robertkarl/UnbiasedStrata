// include/strata/quant/tmac.hpp - T-MAC style bit-plane lookup-table (LUT) quantized GEMV kernels.
//
// Weights are repacked at load time into 32-row interleaved bit-plane tiles (cache-line aligned, MSB-to-LSB bit
// planes followed by FP16 per-group scales and optional FP16 biases in even-then-odd row order).  At run time,
// every 4 activations form a 16-entry uint8 biased partial-sum LUT built once per input vector and reused across
// all output rows (and across gate + up projections) via zero-multiply AVX2 vpshufb or AVX-512BW/VBMI lookups.
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata/quant/types.hpp"

namespace strata::quant {

constexpr int kTmacTileM = 32;
constexpr int kTmacGroupElems = 4;

enum class TmacIsa : int {
    Scalar = 0,
    Avx2 = 1,
    Avx512Bw = 2,
    Avx512Vbmi = 3,
    Neon = 4,
};

struct TmacFormat {
    int bits = 2;          ///< bit-planes per weight: 2, 3, or 4
    int group_size = 32;   ///< weights sharing one scale (and optional bias): 32 or 64
    bool has_bias = false; ///< false: w = s * sum(2^p * u_p); true: w = s * sum(2^p * u_p) + m, u_p in {-1, +1}

    bool valid() const noexcept {
        return (bits == 2 || bits == 3 || bits == 4) && (group_size == 32 || group_size == 64);
    }
    bool operator==(const TmacFormat& o) const noexcept {
        return bits == o.bits && group_size == o.group_size && has_bias == o.has_bias;
    }
    bool operator!=(const TmacFormat& o) const noexcept { return !(*this == o); }
};

/// Best available T-MAC kernel ISA on this CPU, honoring STRATA_FORCE_ISA and STRATA_TMAC_ISA overrides.
TmacIsa tmac_best_isa() noexcept;
const char* tmac_isa_name(TmacIsa isa) noexcept;
bool tmac_isa_ok(TmacIsa isa) noexcept;

/// Recommended T-MAC format for a GGUF tensor type:
///   force_q2 == false (Path A, --cold-lut): preserves each type's native bit tier.
///   force_q2 == true  (Path B, --cold-q2-lut): compacts RAM-resident cold experts into 2-bit bit-planes.
TmacFormat tmac_format_for(Type t, bool force_q2) noexcept;

/// Packed byte geometry (every block and tile is an exact multiple of 64 bytes).
size_t tmac_block_bytes(TmacFormat fmt) noexcept;
size_t tmac_tile_bytes(int k, TmacFormat fmt) noexcept;
size_t tmac_packed_bytes(int m, int k, TmacFormat fmt) noexcept;

/// LUT buffer geometry for one activation vector of length k.
inline size_t tmac_lut_bytes(int k) noexcept { return (size_t) (k / kTmacGroupElems) * 16u; }
inline size_t tmac_lut_blocks(int k, int group_size) noexcept { return (size_t) (k / group_size); }

/// Repacks an M x K float matrix (row-major) into 32-row interleaved bit-plane tiles at dst.
bool tmac_pack_floats(const float* src, int m, int k, TmacFormat fmt, uint8_t* dst);

/// Repacks an M x K GGUF quantized matrix directly into 32-row interleaved bit-plane tiles at dst.
/// Uses exact zero-loss bit extraction for Q2_0 and IQ1_S when fmt matches, and fast Lloyd-Max MSE-optimal
/// quantization for general formats.
bool tmac_pack_matrix(Type src_type, const void* src, size_t src_row_bytes, int m, int k, TmacFormat fmt, uint8_t* dst);

/// Builds the 16-entry uint8 biased (+128) bipolar LUT, per-group scales, and per-group sums for x[0..k-1].
/// lut must hold tmac_lut_bytes(k) bytes; lut_scales and x_sums must hold k / group_size floats.
void tmac_build_lut(const float* x, int k, int group_size, uint8_t* lut, float* lut_scales, float* x_sums,
                    TmacIsa isa = tmac_best_isa());

/// Computes one 32-row tile (or partial tail padded with zeros) against n_toks activation LUTs.
/// out_tiles[t] receives 32 float outputs for token t (contiguous rows r0..r0+31).
void tmac_gemv_tile(const uint8_t* tile, int k, TmacFormat fmt, const uint8_t* const* luts,
                    const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles,
                    TmacIsa isa = tmac_best_isa());

/// Internal x86 / ARM64 tier entry points (compiled in isolated ISA translation units; called only behind tmac_isa_ok()).
namespace tmac_detail {
void build_lut_avx2(const float* x, int k, int group_size, uint8_t* lut, float* lut_scales, float* x_sums);
void gemv_tile_avx2(const uint8_t* tile, int k, int bits, int group_size, bool has_bias, const uint8_t* const* luts,
                    const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles);
void gemv_tile_avx512bw(const uint8_t* tile, int k, int bits, int group_size, bool has_bias, const uint8_t* const* luts,
                        const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles);
void gemv_tile_avx512vbmi(const uint8_t* tile, int k, int bits, int group_size, bool has_bias,
                          const uint8_t* const* luts, const float* const* scales, const float* const* xsums, int n_toks,
                          float* const* out_tiles);
void build_lut_neon(const float* x, int k, int group_size, uint8_t* lut, float* lut_scales, float* x_sums);
void gemv_tile_neon(const uint8_t* tile, int k, int bits, int group_size, bool has_bias, const uint8_t* const* luts,
                    const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles);
}  // namespace tmac_detail

}  // namespace strata::quant

// src/poly/basinkv.hpp - BasinKV sparse KV-cache offload & lookahead prefetch for strata-poly.
//
// Architecture and algorithms are based on BasinKV (Zellige AI, Apache-2.0) and the OasisKV
// lookahead-prefetch architecture (Xiao, Cho, et al., arXiv:2608.08097, 2026), implemented natively
// for strata-poly's row-major NHD FP16 attention caches ([row, H_kv, D]).
//
// Core design invariants:
//   1. Fixed GPU Hot Slab: each managed full-attention layer owns a static FP16 NHD buffer of
//      `W * B` rows (`W = sink_blocks + sparse_blocks + local_blocks`, default `B = 16`, `W = 128`
//      -> 2,048 tokens).
//   2. Short-context bit-identicality: while `seq_len <= W * B`, logical block `b` maps 1:1 to
//      slot `b` (flat row `t = b * B + off`), so unmodified attend() / fdec_f16() / fattn_f16()
//      produce bit-identical outputs to dense FP16 KV caches.
//   3. Zero-hole sparse steady state (`seq_len > W * B`): slots `[0, sink)` hold fixed sink blocks,
//      `[sink, lstart)` hold per-KV-head top-K sparse blocks, `[lstart, W - 1)` hold the local ring
//      of `local - 1` most recently sealed blocks, and slot `W - 1` holds the open tail block with
//      `open_valid = (seq_len - 1) % B + 1` contiguous valid rows at the end.  Every row in
//      `[0, (W - 1) * B + open_valid)` is valid with zero holes, so strata-poly's unmodified
//      attend() and fdec_f16() run directly without an attention mask.
//   4. Compressed GPU block summary index (full history):
//        - Quest INT8 (default): outward-rounded min/max bounds with 1-ULP IEEE-754 guard and
//          dimension-aware radius weight alpha (0.25 for D >= 256 partial-RoPE, 1.0 below).
//        - SphereIndex INT4: randomized Walsh-Hadamard rotated INT4 centroid + FP32 scale +
//          FP16 (r_rope, r_nope) subspace Euclidean radii (`D/2 + 8` B/block).
//   5. Pinned host RAM cold KV tier (UVA zero-copy with automatic non-UVA staging fallback):
//        - INT8 (default): per-token symmetric INT8 + FP32 scale.
//        - WHT-INT4: per-token orthonormal randomized WHT + symmetric INT4 + FP32 scale.
//   6. CUDA-graph-capturable single-token decode: dynamic kernels read device-side position/step
//      scalars, early-exit on non-boundary steps, update `d_eff_pos` for attend()/fdec_f16(), and
//      fork/join the background lookahead stream cleanly inside captured graphs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly {

enum class BasinIndexMode : int32_t {
    kQuestInt8  = 0,  ///< Shrunk-Box INT8 Quest index (2*D + 8 B/block)
    kSphereInt4 = 1,  ///< Fused INT4 WHT SphereIndex (D/2 + 8 B/block, D in {64,128,192,256,320,512})
};

enum class BasinHostQuant : int32_t {
    kInt8    = 0,  ///< Per-token symmetric INT8 host KV (D bytes + FP32 scale per vector)
    kWhtInt4 = 1,  ///< Per-token randomized WHT + symmetric INT4 host KV (D/2 bytes + FP32 scale)
};

enum class BasinGqaReduce : int32_t {
    kMax  = 0,  ///< Max over G = H_q / H_kv query heads sharing a KV head (default)
    kMean = 1,  ///< Mean over G query heads sharing a KV head
};

struct BasinKvConfig {
    int32_t n_layers       = 0;        ///< Number of managed full-attention layers
    int32_t n_head_q       = 0;        ///< Query heads H_q (divisible by n_head_kv)
    int32_t n_head_kv      = 0;        ///< KV heads H_kv
    int32_t head_dim       = 0;        ///< Head dimension D
    int32_t rope_dim       = -1;       ///< Rotary dimensions in [0, head_dim]; < 0 defaults to head_dim
    int32_t block_size     = 16;       ///< Tokens per logical KV block B
    int32_t sink_blocks    = 4;        ///< Always-resident sink blocks [0, sink_blocks)
    int32_t sparse_blocks  = 112;      ///< Per-head dynamic sparse slots [sink_blocks, lstart)
    int32_t local_blocks   = 12;       ///< Local window: (local_blocks - 1) ring + 1 open tail
    int32_t max_seq_len    = 8192;     ///< Maximum logical sequence length in tokens
    int32_t transfer_cap   = 8;        ///< Max cold blocks admitted per KV head per step (1..64)
    float   quest_alpha    = -1.0f;    ///< Shrunk-Box radius weight in [0, 1]; < 0 => auto (0.25 if D>=256 else 1.0)
    float   sphere_beta    = 0.10f;    ///< SphereIndex subspace radius weight beta >= 0
    BasinIndexMode index_mode = BasinIndexMode::kQuestInt8;
    BasinHostQuant host_quant = BasinHostQuant::kInt8;
    BasinGqaReduce gqa_reduce = BasinGqaReduce::kMax;
    bool    successor_cofetch = true;  ///< 1-hop successor co-fetch (prevents block-boundary induction splits)
    bool    disable_uva       = false; ///< Force non-UVA staging fallback (for testing or restricted containers)
    int32_t device_id         = 0;     ///< GPU device index
    uint64_t wht_seed         = 2026ULL;

    int32_t resident_blocks() const noexcept { return sink_blocks + sparse_blocks + local_blocks; }
    int32_t local_slot_start() const noexcept { return sink_blocks + sparse_blocks; }
    int32_t tail_slot() const noexcept { return resident_blocks() - 1; }
    int32_t resident_tokens() const noexcept { return resident_blocks() * block_size; }
    int32_t max_blocks() const noexcept {
        if (block_size <= 0 || max_seq_len <= 0) return 0;
        const int64_t m = (static_cast<int64_t>(max_seq_len) + block_size - 1) / block_size;
        return m > INT32_MAX ? INT32_MAX : static_cast<int32_t>(m);
    }
    int32_t gqa_group() const noexcept { return n_head_kv > 0 ? (n_head_q / n_head_kv) : 0; }
    int32_t host_kv_dim() const noexcept { return host_quant == BasinHostQuant::kWhtInt4 ? (head_dim / 2) : head_dim; }
    float   effective_alpha() const noexcept {
        if (quest_alpha >= 0.0f) return quest_alpha;
        return head_dim >= 256 ? 0.25f : 1.0f;
    }
    int32_t effective_rope_dim() const noexcept {
        if (rope_dim < 0 || rope_dim > head_dim) return head_dim;
        return rope_dim;
    }
};

struct BasinKvFootprint {
    size_t gpu_hot_kv_bytes  = 0;
    size_t gpu_index_bytes   = 0;
    size_t gpu_meta_bytes    = 0;
    size_t gpu_total_bytes   = 0;
    size_t host_pinned_bytes = 0;
};

/// Partition a requested `resident_tokens` budget (multiple of 256, >= 256) into
/// (sink_blocks, sparse_blocks, local_blocks) at `block_size` (default 16).
void basinkv_partition_window(int32_t resident_tokens, int32_t block_size,
                              int32_t& sink_blocks, int32_t& sparse_blocks, int32_t& local_blocks);

/// Validate a BasinKvConfig; throws std::invalid_argument on invalid geometry or options.
void basinkv_validate_config(const BasinKvConfig& cfg);

/// Analytical GPU and pinned host memory footprint (usable before init()).
BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg) noexcept;

/// True for head dimensions supported by SphereIndex INT4 / WHT-INT4 ({64, 128, 192, 256, 320, 512}).
bool basinkv_wht_dim_supported(int32_t head_dim) noexcept;

/// Deterministic SplitMix64 +/-1.0f WHT sign vector generator.
void basinkv_generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out);

/// Parse index mode string ("quest" or "sphere"); throws std::invalid_argument on unknown value.
BasinIndexMode basinkv_parse_index_mode(const std::string& name);

/// Parse host quant mode string ("int8" or "wht_int4"); throws std::invalid_argument on unknown value.
BasinHostQuant basinkv_parse_host_quant(const std::string& name);

const char* basinkv_index_mode_name(BasinIndexMode mode) noexcept;
const char* basinkv_host_quant_name(BasinHostQuant mode) noexcept;

/// True when this build includes the GPU implementation (CUDA or HIP; false on Metal).
bool basinkv_gpu_available() noexcept;

/// Multi-layer BasinKV GPU Hot-Slab + Compressed Block Index + Pinned Host KV Pool.
/// Hot slabs are FP16 row-major NHD `[W * B, H_kv, D]`, matching strata-poly's attend() and fdec_f16().
class BasinKvPool {
public:
    BasinKvPool();
    ~BasinKvPool();

    BasinKvPool(const BasinKvPool&) = delete;
    BasinKvPool& operator=(const BasinKvPool&) = delete;

    void init(const BasinKvConfig& cfg);
    void destroy();

    bool is_initialized() const noexcept;
    bool is_using_uva() const noexcept;
    const BasinKvConfig& config() const noexcept;
    BasinKvFootprint footprint() const noexcept;

    /// Reset all layers (or one layer) to seq_len = 0, step = 0.
    void reset_all(void* main_stream = nullptr);
    void reset_layer(int32_t layer, void* main_stream = nullptr);

    /// Truncate all layers (or one layer) back to logical length `new_seq_len`.
    /// Preserves host KV & GPU index for `[0, new_seq_len)`, re-seeds hot slabs and page tables,
    /// and maintains the zero-hole invariant.
    void truncate_all(int32_t new_seq_len, void* main_stream = nullptr);
    void truncate_layer(int32_t layer, int32_t new_seq_len, void* main_stream = nullptr);

    /// FP16 NHD `[W * B, H_kv, D]` GPU hot-slab pointers for `layer`.
    uint16_t* hot_k(int32_t layer) const noexcept;
    uint16_t* hot_v(int32_t layer) const noexcept;

    /// Device-side effective position for attend()/fdec_f16() inside CUDA Graphs:
    /// `*d_eff_pos = (pos < W * B) ? pos : ((W - 1) * B + (pos % B))`.
    const long long* d_eff_pos(int32_t layer) const noexcept;

    /// Device-side page table `[H_kv, W]` mapping `(kv_head, slot)` -> logical block ID.
    const int32_t* d_gpu_to_cpu(int32_t layer) const noexcept;

    /// Effective attention position on host for eager attend()/fdec_f16() at logical `pos`.
    int64_t effective_pos(int64_t pos) const noexcept;

    int32_t seq_len(int32_t layer) const noexcept;
    int32_t resident_tokens() const noexcept;

    /// Stream-ordered join of any pending background lookahead for `layer` onto `main_stream`.
    void wait_layer_ready(int32_t layer, void* main_stream = nullptr);

    /// Stream-ordered join of all pending lookaheads onto `main_stream` (before graph capture/launch).
    void join_all_pending(void* main_stream);

    /// Join forked background stream back into `main_stream` inside a CUDA graph capture before EndCapture.
    void join_bg_in_capture(void* main_stream);

    /// Mark device-side sequence counters dirty when launching a cached CUDA graph replay.
    void mark_device_state_dirty() noexcept;

    /// Synchronize host-side `seq_len`/`step` mirrors from device scalars if dirty.
    void sync_host_state(void* main_stream = nullptr);

    /// Host-blocking sync of the background lookahead stream (diagnostics / teardown / tests).
    void sync_background();

    /// Streaming chunked prefill: appends `n_tokens` FP32 NHD `[n_tokens, H_kv, D]` starting at
    /// `start_pos`. Auto-truncates if `start_pos < layer.seq_len`. Flushes all newly completed
    /// blocks to pinned host KV, seals their GPU index, and updates the GPU hot slab.
    void append_prefill_chunk_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                  int32_t start_pos, int32_t n_tokens, void* main_stream = nullptr);

    /// Reconstruct logical rows `[row0, row0 + count)` into contiguous FP16 NHD GPU buffers
    /// `dst_k_f16` / `dst_v_f16` (`[count, H_kv, D]`) from pinned host KV + any open-tail rows
    /// in the hot slab. Used for exact chunked prefill online softmax.
    void materialize_range_f16(int32_t layer, int32_t row0, int32_t count,
                               uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream = nullptr);

    /// Eager single-token decode append from FP32 `[H_kv, D]`. Auto-truncates if `pos < seq_len`.
    void append_decode_token_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                 int32_t pos, void* main_stream = nullptr);

    /// Eager asynchronous lookahead on background stream from FP32 query `[H_q, D]`.
    void submit_lookahead_f32(int32_t layer, const float* q_f32, void* main_stream = nullptr,
                              int32_t cap_override = -1);

    /// CUDA-graph-capturable single-token decode append (requires `is_using_uva()`).
    /// If `d_pos_ptr != nullptr`, reads logical position from `*d_pos_ptr`; otherwise reads `*d_seq_len`.
    /// Updates `*d_seq_len = pos + 1` and `*d_eff_pos`.
    void append_decode_token_graph_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                       const long long* d_pos_ptr, void* main_stream = nullptr);

    /// CUDA-graph-capturable lookahead (requires `is_using_uva()`). Forks `bg_stream_` inside capture;
    /// caller MUST call `join_bg_in_capture(main_stream)` before `cudaStreamEndCapture`.
    void submit_lookahead_graph_f32(int32_t layer, const float* q_f32, void* main_stream = nullptr,
                                    int32_t cap_override = -1);

    /// Conversation cache / session snapshot helpers (FP16 NHD rows on host).
    void export_rows_f16(int32_t layer, int32_t first, int32_t count,
                         uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream = nullptr);
    void import_rows_f16(int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                         int32_t first, int32_t count, void* main_stream = nullptr);

    // ---- Test & diagnostic helpers ----
    void score_layer_f32(int32_t layer, const float* q_f32, float* scores_out_dev, void* stream = nullptr);
    void run_select_from_scores(int32_t layer, const float* scores_dev,
                                int32_t elig_start, int32_t elig_end, int64_t step,
                                int32_t cap_override = -1, void* stream = nullptr);
    void read_page_tables(int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                          std::vector<int32_t>& cpu_to_gpu, void* stream = nullptr);
    void read_quest_index(int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                          std::vector<float>& k_min_scale, std::vector<float>& k_max_scale,
                          void* stream = nullptr);
    void read_sphere_index(int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                           std::vector<uint16_t>& radii_f16, void* stream = nullptr);
    uint64_t read_admitted_count(int32_t layer, void* stream = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::poly

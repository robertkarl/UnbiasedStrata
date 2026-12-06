// src/poly/dflash2_poly.hpp - standalone DFlash2 speculative drafter for strata-poly (CUDA & HIP; Metal stub).
//
// Loads directly from a HuggingFace / SpecForge DFlash2 directory (`config.json` + `model.safetensors`), such as
// RadixArk/Qwen4-35B-A3B-Dflash2, with native BF16, Q8_0, and Q4_0 matrix weight support (in-memory GPU quantization
// and tiling at load time — no external packing step required).
//
// Architecture (verified for RadixArk/Qwen4-35B-A3B-Dflash2):
//   context:  concat tapped target hidden states [n, n_taps * N] -> fc -> hidden_norm
//             -> per-layer k_proj (k_norm + NeoX RoPE) & v_proj -> KV ring slot (pos % kRing)
//   block:    B rows (anchor + (B - 1) mask tokens, B <= 8):
//             per layer: rms -> attention_conv.prepare -> q/k/v -> q/k norm + RoPE
//                        -> GQA attention over KV ring + block keys (sliding window, is_causal from config.json)
//                        -> o_proj -> attention_conv.finish + residual
//                        -> rms -> mlp_conv.prepare -> SwiGLU (gate, up, down) -> mlp_conv.finish + residual
//   selector: final rms -> target device LM head (rows 1..B-1) -> top-16 -> rank-256 bilinear path walk
//
// Reuses the target model's device-side `token_embd` (or host fallback with GPU-cached mask row) and `output.weight`
// without duplicating the LM head unless an explicit draft vocabulary shortlist is supplied.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::poly {

class DFlash2Drafter {
public:
    static constexpr int kMaxRows = 8;      ///< max block size (anchor + up to 7 mask rows)
    static constexpr int kMaxDrafts = 7;    ///< max drafted tokens per round
    static constexpr int kRing = 2064;      ///< KV ring slots per layer (2048 sliding window + 16 slack)
    static constexpr int kTopK = 16;        ///< candidate selector top-k

    enum class WeightQuant {
        kAuto = 0,   ///< default: respects STRATA_POLY_DF2_QUANT (bf16/q8_0/q4_0), else kQ8_0
        kBF16 = 1,   ///< native BF16 weights (Tensor Core m16n8k16 on sm_80+, FP32 fallback on HIP/older)
        kQ8_0 = 2,   ///< GPU-quantized tiled Q8_0 weights (dp4a / INT8 TC m16n8k32)
        kQ4_0 = 3,   ///< GPU-quantized tiled Q4_0 weights (dp4a / INT8 TC m16n8k32)
    };

    struct LoadOptions {
        WeightQuant quant = WeightQuant::kAuto;
        bool codebook_q4 = false;     ///< quantize selector codebooks to Q4_0 rows (~183 MiB VRAM saved)
        bool head_q4 = false;         ///< opt-in 4-bit (Q4_0) draft LM head copy (CUDA & HIP; target head untouched)
        int target_n_layer = 0;       ///< if > 0, enforces 0 <= tap < target_n_layer for every tap layer
        int target_n_embd = 0;        ///< if > 0, enforces hidden_size == target_n_embd
        int target_n_vocab = 0;       ///< if > 0, enforces draft vocab <= target_n_vocab
    };

    struct Config {
        int hidden_size = 0;
        int num_layers = 0;
        int num_heads = 0;
        int num_kv_heads = 0;
        int head_dim = 128;
        int intermediate_size = 0;
        int64_t vocab_size = 0;
        int block_size = 8;
        int sliding_window = 2048;
        bool use_sliding_window = true;
        bool is_causal = true;
        bool use_gemma_norm = false;
        float rope_theta = 10000000.0f;
        float rms_norm_eps = 1e-6f;
        int conv_kernel_size = 2;
        int conv_group_size = 16;
        int selector_rank = 256;
        int selector_top_k = 16;
        int mask_token_id = 0;
        float output_multiplier = 1.0f;
        float logit_softcap = 0.0f;
        std::vector<int> tap_layers;
    };

    /// Device embedding gather callback: tok_dev[0..n-1] -> out_dev[n][hidden_size] fp32 on stream.
    using EmbedFn = std::function<void(const int32_t* tok_dev, int n, float* out_dev, void* stream)>;
    /// Host embedding fallback: token id -> out_host[hidden_size] fp32.
    using HostEmbedFn = std::function<void(int32_t token, float* out_host)>;

    DFlash2Drafter();
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    /// Load directly from a directory containing `config.json` + `model.safetensors`, or a `.safetensors` file path.
    bool load(const std::string& path, int device, std::string& err, const LoadOptions& opts);
    bool load(const std::string& path, int device, std::string& err) { return load(path, device, err, LoadOptions{}); }

    /// Strict bounds check: 0 <= tap < target_n_layer for every tap layer (and non-empty).
    bool validate_taps(int target_n_layer, std::string& err) const;

    /// Bind target model's device-side `token_embd` buffer (GGUF type: F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K,
    /// Q6_K, IQ4_NL, IQ4_XS). Zero copy; runs directly inside the captured CUDA/HIP graph.
    bool bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err);

    /// Bind a custom device embedding gather callback (runs inside the captured CUDA/HIP graph).
    bool bind_embed_fn(EmbedFn fn, std::string& err);

    /// Bind a host embedding lookup (when the target keeps `token_embd` host-mapped, as Engine::tok_embd_ does).
    /// Pre-caches the constant mask token row in VRAM once and stages the anchor row via mapped pinned memory.
    bool bind_host_embed(HostEmbedFn fn, std::string& err);

    /// Bind target model's device-side `output.weight` (GGUF type: F32, BF16, or any native_mmvq type such as Q6_K).
    /// When `draft_vocab` is empty, reuses `head_w_dev` in place with zero extra weight VRAM.
    /// When `draft_vocab` is non-empty, gathers those rows once on GPU and maps candidate indices back via `draft_vocab`.
    bool bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                   const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale = 1.0f);

    /// Reset KV ring (invalidates all prior context slots via epoch increment).
    void reset();

    /// Ingest `n` context rows of concatenated tapped features (`taps_dev`: [n][n_taps * N] fp32 on device)
    /// for positions `[pos0, pos0 + n)`. Supports arbitrary `n` (batched in chunks of 64 during prefill).
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);

    /// Async context ingestion for `n <= kMaxRows` rows; follow with context_wait() (or next draft()/context()).
    bool context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool context_wait(std::string& err);

    /// Pre-capture CUDA/HIP graphs for n_new = 0..kMaxRows on the fixed device buffer `taps_dev` (typically landing()).
    bool prepare(const float* taps_dev, std::string& err);

    /// One draft round:
    ///   - if n_new > 0 (1..kMaxRows): ingests `n_new` context rows from `taps_dev` at `[pos0, pos0 + n_new)`
    ///     and drafts a block starting at anchor position `s = pos0 + n_new`.
    ///   - if n_new == 0: drafts a block starting at anchor position `s = pos0` using already-ingested context.
    /// Writes `max_drafts()` token IDs and selector probabilities to `drafts` and `probs`.
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
               int32_t* drafts, float* probs, std::string& err);

    /// Split async draft API: launch graph on internal stream, then wait and read picks.
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err);
    bool draft_finish(int32_t* drafts, float* probs, std::string& err);

    /// Limit candidate rows evaluated by the LM head / selector (`1..block_size-1`). Drops captured graphs if changed.
    void set_max_drafts(int n);
    int max_drafts() const;

    /// Toggle CUDA/HIP graph execution (enabled by default; useful for diagnostics / profiling).
    void set_graphs_enabled(bool on);

    // ---- Inspection & diagnostics ----
    bool loaded() const;
    bool bound() const;
    const Config& config() const;
    WeightQuant weight_quant() const;
    const char* weight_quant_name() const;
    bool codebook_q4() const;
    int device() const;
    uint64_t vram_bytes() const;
    float* landing() const;   ///< fixed device buffer [kMaxRows][n_taps * N] for target layer taps
    void* stream() const;     ///< drafter's primary cudaStream_t / hipStream_t

    int n_taps() const { return (int) config().tap_layers.size(); }
    const std::vector<int>& tap_layers() const { return config().tap_layers; }
    int mask_token() const { return config().mask_token_id; }
    int block_size() const { return config().block_size; }
    int hidden_size() const { return config().hidden_size; }
    bool is_causal() const { return config().is_causal; }

    /// Diagnostics / unit tests: copy the final normalized block hidden states [block_size][N] of the last draft().
    bool debug_final_hidden(std::vector<float>& out, std::string& err);
    /// Diagnostics / unit tests: copy the top-16 candidate IDs and unary logits [max_drafts][16] of the last draft().
    bool debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err);

    /// Target-model tap helper: out[r * out_stride + i] = mean_{c < hc} R[(r * hc + c) * n_embd + i].
    static void tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride,
                            int n_embd, int hc, int rows, void* stream);
    /// Target-model tap helper (single stream copy): out[r * out_stride + i] = src[r * src_stride + i].
    static void tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride,
                              int n_embd, int rows, void* stream);

    /// Timing counters (ms).
    double ms_draft = 0.0;
    double ms_gpu = 0.0;
    double ms_ctx = 0.0;
    double ms_capture = 0.0;
    int64_t rounds = 0;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::poly

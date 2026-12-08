// src/poly/inkling2_kernels.hpp - the kernels only Inkling 2's layers use (inkling2.cpp).  CUDA and HIP.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// The residual streams a mix reads: the earlier blocks' inputs and the current stream, a row a token each.
struct InkStates {
    static constexpr int kMax = 6;
    const float* p[kMax] = {};
    int n = 0;
};

/// The model's attention over the depth: each of a token's n states is RMS-normed (eps 1e-6, no weight), scored
/// against a learned query (their dot product over sqrt(n_embd)), and the softmax of the scores weighs the normed
/// states' sum.  `query` holds n_query queries of n_embd; out[j] gets query j's rows.
void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream);
/// ink_mix() of `rows` rows for `jobs` queries sets (up to 12) over the same states, in one launch with the same bits:
/// job k's n_query queries at query[k], its outputs out[k * n_query + j].
void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs,
                  int n_embd, void* stream, int rows = 1);
/// ink_mix() and then rms_norm() of out[0] (weight norm_w, null: none) into norm_out, in one launch with the same bits.
void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8 = nullptr, bool ffn = false);
/// With q8 (one or more rows): the norm also quantized there as native_quantize_q8_1() does it; with ffn the norm is
/// native_add_rms_norm_q8_1()'s instead of rms_norm()'s (and q8 is required).  The same bytes.

/// One row's rms_norm_many() of 1 to 3 inputs (a rows a launch of sum_threads(n) threads), each also quantized into
/// q8[j] as native_quantize_q8_1() does it.  The same bytes.
void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n,
                      float eps, void* stream);
/// Multi-row ink_norm_many_q8() for `rows` rows of 1 to 3 inputs in one launch, each row bit-identical to one row.
void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count,
                           int n, int rows, float eps, void* stream);
#if defined(STRATA_GPU_METAL)
void ink_add_norm_q8_rows(float* x, const float* add, const float* w, float* y, void* q8, int n, int rows, float eps,
                          void* stream);
#endif
/// Multi-row ink_control3_gate() for `rows` rows in one launch, each row bit-identical to one row.
void ink_control3_gate_rows(const float* const* cur, const float* const* msg, const float* const* ch,
                            const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                            int rows, void* stream, int count = 3, bool bf16 = false);
/// Multi-row ink_gate_norm_q8() for `rows` rows in one launch, each row bit-identical to one row.
void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                           const float* w, float* y, void* q8, int n, int rows, float eps, void* stream);

/// One row's ink_gate() into out, then native_add_rms_norm_q8_1() of out (weight w) into y and q8.  The same bytes.
void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                      const float* w, float* y, void* q8, int n, float eps, void* stream);

/// out = [rms_norm(cur) | rms_norm(msg)] a token (eps 1e-6, no weight): what a loop controller's down matrix takes.
void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream);
/// ink_cat_norm() of 1 to 3 pairs in one launch.
void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd,
                      int rows, void* stream);
/// ink_cat_norm_set() and then gemv_set() of each pair with its controller's F32 down matrix (rank outputs of
/// 2 * n_embd values) into ch[j], in one launch with the same bits.  False, with nothing launched, where gemv_set()
/// would run another block.  With bf16 the matrices are BF16 (--loop-bf16).
bool ink_ctrl_down(const float* const* cur, const float* const* msg, const void* const* down, float* const* ch,
                   int count, int n_embd, int rank, int rows, void* stream, bool bf16 = false);
/// ink_ctrl_down()'s one-pass kernel (opt-in, other bits: STRATA_INK_FAST_CTRL=1), set for the process by its kernel
/// test; the variable is read at the first call otherwise.  CUDA only: under HIP it stays off.
void ink_set_fast_ctrl(bool on);

/// ink_gate() of 1 to 3 controllers in one launch.  Every cur is read before any out is written, so an out may be
/// any of the cur.
/// One token's three controllers (or `count`) after their down products: value i's gain and forget (gemv_set()'s,
/// rank values wide, rank under 128) and its gate (ink_gate()), a warp a value for the three, in one launch with the
/// same bits.  Every cur is read before an out is written.  With bf16 the matrices are BF16.
void ink_control3_gate(const float* const* cur, const float* const* msg, const float* const* ch,
                       const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                       void* stream, int count = 3, bool bf16 = false);
void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain,
                  const float* const* forget, float* const* out, int count, size_t n, void* stream);

/// A prompt's controller after its down product: gain = ch gain_w^T and forget = ch forget_w^T (rank values in, n_embd
/// out, F32 or with bf16 BF16 matrices), then ink_gate() of them, in one launch.  Each product is one fmaf after the
/// other in the rank's order: the bits of lin_pair()'s hipblasSgemm on gfx1201 (inkling2_test: ctrl_up_gate).  False,
/// with nothing launched, for a rank other than 64.  out may be cur.
bool ink_ctrl_up_gate(const float* cur, const float* msg, const float* ch, const void* gain_w, const void* forget_w,
                      float* out, int n_embd, int rank, int rows, void* stream, bool bf16 = false);
/// out = cur - tanh(forget) * cur + tanh(gain) * msg, n values.  out may be cur.
void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream);

/// The causal short convolution with its residual, for `rows` tokens of `channels` values:
/// out = (x[t] + sum_j x[t - taps + 1 + j] * w[j] + sum_lag x[t - lag] * dyn[t][lag + taps * head]) * norm,
/// norm = 1 / sqrt((dyn ? 2 : 1) * taps + 1).  w is [taps] a channel; dyn (null: none) is taps * heads a token, a
/// channel's head being its place in channels / heads.  `state` holds the taps - 1 inputs before the first token,
/// oldest first, a row of channels each, and is left holding the last taps - 1 of this call's.  out is not x.
/// With snap, the state after each token t of the call that snap_bits names (bit t) also goes to snap, the j-th such
/// state at snap + j * snap_stride floats (a window's snapshots: Engine::snap_at_).
void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap = nullptr, size_t snap_stride = 0, unsigned snap_bits = 0);

/// One token's ink_conv() (no dyn, one head) and its state, out written, then the stream acc updated: mode 0
/// acc = acc + out * a (axpy()), mode 1 keep = acc and then acc = out, mode 2 acc = out.  The same bits.
void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream);
/// The most tokens a launch of the _rows kernels takes: Engine::step()'s rows, each a token of its own sequence with
/// its own convolution states and caches (Inkling2::layer_head()).  Each token gets the bits its own launch gives it.
constexpr int kInkRows = 32;
/// A state for each token of a _rows launch.
struct InkStateRows {
    float* p[kInkRows] = {};
};
/// ink_conv_add() of `rows` tokens of different sequences in one launch: token t's x, out, acc and keep (null: none)
/// a row of channels on from the ones given, its state state.p[t].
void ink_conv_add_rows(const float* x, const InkStateRows& state, const float* w, float* out, float* acc, float* keep,
                       float a, int mode, int channels, int taps, int rows, void* stream);
/// One token's routed experts' sum into fo (moe_sum() onto zeros: fo = 0 + the n_used rows of x weighted by w, each
/// weight first times scale[ids[k]] where scale is set, expert_weights()'s product), then ink_conv_add() of fo in
/// mode 0, in one launch with the same bits.
void ink_moe_conv_add(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                      void* stream);
/// One token's ink_conv_add() followed immediately by ink_mix_norm() over `states` (states.p[states.n - 1] == acc;
/// in mode 1, states.p[states.n - 2] == keep), in one launch with the same bits.
#if defined(STRATA_GPU_METAL)
void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode,
                  int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8 = nullptr);
#else
void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode,
                  int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8 = nullptr, bool ffn = false);
#endif
/// One token's ink_moe_conv_add() followed immediately by ink_mix_norm() over `states` (states.p[states.n - 1] == acc),
/// in one launch with the same bits.
void ink_moe_conv_mix(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* fc, float* acc, float a, int taps, const InkStates& states,
                      const float* query, int n_query, float* const* out, int n_embd, const float* norm_w,
                      float* norm_out, float eps, void* stream, void* q8 = nullptr);
/// Multi-row (1..8) ink_moe_conv_add() with optional conv snapshots (eliminates memset + moe_sum + ink_conv_few).
void ink_moe_conv_add_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                           float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                           int rows, void* stream, float* snap = nullptr, size_t snap_stride = 0,
                           unsigned snap_bits = 0);
/// Multi-row (1..8) MoE weighted sum into fo.
void ink_moe_sum_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      int channels, int rows, void* stream);
/// Multi-row (2..8) ink_conv_mix() reading state read-only; follow with ink_conv_state_update().
#if defined(STRATA_GPU_METAL)
void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a,
                       int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out,
                       int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream,
                       void* q8 = nullptr);
#else
void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a,
                       int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out,
                       int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream,
                       void* q8 = nullptr, bool ffn = false);
#endif
/// Updates a convolution state and optional window snapshots from `x`.
void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap,
                           size_t snap_stride, unsigned snap_bits, void* stream);
void ink_conv_state_update2(const float* x0, float* state0, float* snap0, int rows0, const float* x1, float* state1,
                            float* snap1, int rows1, int channels, int taps, size_t snap_stride, unsigned snap_bits,
                            void* stream);
#if defined(STRATA_GPU_METAL)
void ink_warmup();
#endif

/// Each head's `dim` values, times scale (null: none; [dim] a head), brought down to an L2 norm of at most `thr`
/// (the norm has 1e-6 added), then times tau = 1 + alpha * log(max(1, (pos + row + 1) / floor)) when alpha > 0.
/// With `at` (a recorded launch), row t's position is what the card holds at at[2 * t] when the launch runs.
void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void* stream, const long long* at = nullptr);

/// Each head's `dim` values divided by their RMS (eps inside the root, no weight).
void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream);

/// Four of ink_clip() (rms false) or ink_head_rms() (rms true; eps), on `rows` tokens, in one launch: the same bits.
struct InkClips {
    float* x[4] = {};
    const float* scale[4] = {};
    float thr[4] = {}, alpha[4] = {}, floor[4] = {1.f, 1.f, 1.f, 1.f};
    int dim[4] = {}, heads[4] = {};
    bool rms[4] = {};
    float eps = 0.f;
    long long pos = 0;
    const long long* at = nullptr;
    int rows = 0;
    /// With a job's cache (fp16, heads * dim a cell), its rows then stored at cells pos + row (at[0] + row with at),
    /// modulo ring where ring > 0, as store_f16(), store_f16_at() and ink_store_ring() store them.
    uint16_t* cache[4] = {};
    int ring = 0;
    bool kv8 = false;   ///< the caches are FP8 (InkAttn::kv8)
    bool kvq8 = false;  ///< the caches are Q8_0 (InkAttn::kvq8)
    bool kvq4 = false;  ///< the caches are Q4_0 (InkAttn::kvq4)
};
void ink_clips(const InkClips& c, void* stream);

/// One job of ink_conv_few(): ink_conv()'s arguments (snap null: no snapshots) and, with acc, the stream's update
/// after it as ink_conv_add()'s mode makes it: 0 acc += out * a, 1 keep = acc then acc = out, 2 acc = out.
struct InkConv {
    const float* x = nullptr;
    float* state = nullptr;
    const float* w = nullptr;
    const float* dyn = nullptr;
    float* out = nullptr;
    float* snap = nullptr;
    float* acc = nullptr;
    float* keep = nullptr;
    float a = 1.f;
    int mode = 0;
    float norm = 0.f;   ///< ink_conv_few() sets it
};
constexpr int kConvFew = 8;   ///< ink_conv_few()'s rows at most
/// ink_conv() of a call of 1 to kConvFew tokens, one heads-wide job or two (b.x null: one), in one launch.
void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void* stream,
                  size_t snap_stride, unsigned snap_bits);

/// x *= sigmoid(gate), n values.
void ink_mul_sigmoid(float* x, const float* gate, size_t n, void* stream);

/// `rows` tokens' rows of n values into an fp16 cache as rows (pos + t) % ring.
void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void* stream);

/// logits[i] = cap * tanh(logits[i] / cap) for the first n_keep, -infinity for the rest of n_all, a row each.
void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream);

/// LoopCD-Hidden in-place extrapolation: dst[i] += omega * (dst[i] - ref[i]), n values.
void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void* stream);

/// Expert Deferral for Inkling 2 (non-doorbell single-sequence path: eval/window): injects deferred CPU expert sum
/// `def` (rows x channels) from the previous MoE step into its target residual stream `dst` through the previous
/// layer's linear ffn_post_conv weights `prev_w`, and patches `prev_state` (plus optional window snapshots `prev_snap`)
/// so future tokens see exact convolution history.
void ink_defer_add(const float* def, float* dst, const float* prev_w, float* prev_state, float* prev_snap,
                   size_t snap_stride, unsigned snap_bits, int channels, int taps, int rows, void* stream);
/// Same for multi-sequence step() rows (each row is an independent sequence, no cross-row convolution).
void ink_defer_add_rows(const float* def, float* dst, const float* prev_w, const InkStateRows& prev_state,
                        int channels, int taps, int rows, void* stream);
#if !defined(STRATA_GPU_METAL)
/// Doorbell merge with Inkling 2 exact ffn_post_conv injection: waits for seq[2] (previous deferred share) and seq[1]
/// (current immediate share), adds hy_imm -> fo, injects hy_def[seq[2]&1] -> def_dst through prev_w (and patches
/// prev_state), then advances seq[2] = seq[3], seq[3] = 0, seq[1] = 0.  When prev_w is null, adds hy_def directly onto
/// def_dst (naive/fo ablation).
void bell_add_ink_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                        const float* hy_def0, const float* hy_def1, float* def_dst, const float* prev_w,
                        float* prev_state, int channels, int taps, int rows, void* stream);
#endif

/// One token's ink_conv() of K and V with their states, ink_clip() of Q, K and the relative positions' values,
/// ink_head_rms() of V, and the stores of K and V as cache row p, or p % ring when ring > 0 (p: pos, or at[0] when the
/// card holds it), in one launch with the same bits.  Heads of up to 128 values.
struct InkQkv {
    float* q = nullptr;                 ///< n_head * dim, clipped in place
    const float* q_scale = nullptr;
    float* r = nullptr;                 ///< n_head * n_rel, clipped in place
    const float* r_scale = nullptr;
    const float* kraw = nullptr;        ///< n_kv * dim: the products the convolutions take
    const float* vraw = nullptr;
    float* kstate = nullptr;
    float* vstate = nullptr;
    const float* kw = nullptr;
    const float* vw = nullptr;
    const float* kdyn = nullptr;        ///< null: none
    const float* vdyn = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    uint16_t* keys = nullptr;
    uint16_t* vals = nullptr;
    const long long* at = nullptr;
    int64_t pos = 0;
    float qk_thr = 0.f, rel_thr = 0.f, alpha = 0.f, floor = 1.f, eps = 0.f;
    int n_head = 0, n_kv = 0, dim = 0, n_rel = 0, taps = 0, ring = 0;
    bool kv8 = false;   ///< the caches are FP8 (InkAttn::kv8)
    bool kvq8 = false;  ///< the caches are Q8_0 (InkAttn::kvq8)
    bool kvq4 = false;  ///< the caches are Q4_0 (InkAttn::kvq4)
};
void ink_qkv(const InkQkv& a, void* stream);
/// Window (2..8 contiguous rows of one sequence) fused K/V conv + snapshots + Q/K/V/R clips + KV cache store.
void ink_qkv_win(const InkQkv& a, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits,
                 void* stream);
/// ink_qkv() of `rows` tokens of different sequences in one launch: token t's rows of q, r, kraw, vraw, kdyn, vdyn, k
/// and v a token's on from a's, its states and caches here, and its position what the card holds at a.at[2 t] (a.at
/// is required; a.pos is not read).
struct InkQkvRows {
    float* kstate[kInkRows] = {};
    float* vstate[kInkRows] = {};
    uint16_t* keys[kInkRows] = {};
    uint16_t* vals[kInkRows] = {};
};
void ink_qkv_rows(const InkQkv& a, const InkQkvRows& r, int rows, void* stream);

/// The attention of `rows` tokens from position pos over the keys and values of an fp16 cache.  A key at distance
/// d = the query's position - its own scores scale * q.k + bias(d) - sink, where bias(d) is the dot product of the
/// query's n_rel values (r) with rel_bias's column d, and 0 from `extent` on; a softmax with one more term of
/// score 0 weighs the values.  With `window` > 0 only the keys at distances under it are read.  The cache's row
/// of a position is the position, or its remainder by `ring` when ring > 0.  Head h reads the keys of head
/// h / (n_head / n_kv).  `score` is scratch of score_n floats, ink_attend_floats() a token: the tokens are taken
/// as many at a time as fit.  Heads of 64 or 128 values, up to 4 on a key head, up to 32 relative values.
struct InkAttn {
    const float* q = nullptr;        ///< rows * n_head * dim
    const float* r = nullptr;        ///< rows * n_head * n_rel
    const float* sink = nullptr;     ///< rows * n_head
    const uint16_t* keys = nullptr;  ///< n_kv * dim halves a cache row
    const uint16_t* vals = nullptr;
    const float* rel_bias = nullptr; ///< n_rel values a distance, `extent` distances
    const float* gate = nullptr;     ///< rows * n_head * dim: out times sigmoid(gate) (ink_mul_sigmoid()); null: none
    void* q8 = nullptr;              ///< one token: out also quantized here, native_quantize_q8_1()'s bytes
    float* out = nullptr;            ///< rows * n_head * dim
    float* score = nullptr;
    size_t score_n = 0;
    int64_t pos = 0;
    /// a recorded launch: token t's position is what the card holds at at[2 * t] when the launch runs, and `room`
    /// is the most rows such a token reads (what the scratch is laid out for)
    const long long* at = nullptr;
    int room = 0;
    int rows = 0, n_head = 0, n_kv = 0, dim = 0, n_rel = 0, extent = 0, window = 0, ring = 0;
    float scale = 1.f;
    /// the caches are FP8 E4M3: a row the n_kv heads' dim codes, then a float scale a head (its largest magnitude
    /// over 448), ink_kv8_row() bytes; else fp16, n_kv * dim halves a row
    bool kv8 = false;
    /// the caches are Q8_0: a row the n_kv heads' dim int8 codes, then a half scale for each block of 32 values in
    /// the codes' order (a block's largest magnitude over 127), ink_kvq8_row() bytes
    bool kvq8 = false;
    /// the caches are Q4_0: a row the n_kv heads' dim 4-bit codes (a block's byte j its values j and j + 16, low
    /// then high nibble, both over 8), then a half scale for each block of 32 values in the codes' order (a block's
    /// largest magnitude over 8), ink_kvq4_row() bytes
    bool kvq4 = false;
    /// STRATA_KV_INT8, with kvq8: a full layer's (window 0) token that reads 32,768 keys or more takes its scores by
    /// __dp4a, its queries quantized to Q8_0 codes too (a 32-value block's delta its largest |value| / 127).  Other
    /// arithmetic, so other bits; window layers, the other tokens, the values and ink_attend_batch() ignore it.  The
    /// engine sets it for decode only (Inkling2::layer_head()).
    bool int8_dot = false;
    /// BasinKV (--basinkv): attend over a zero-hole NHD FP16 hot slab of up to `hot_cap` rows (`W * B`).
    /// When `hot_cap > 0`, `nk = (hot_eff_pos ? *hot_eff_pos : pos) + 1`, and `hot_slot_blk` (`gpu_to_cpu`
    /// `[n_kv, hot_cap / 16]`) maps `(kv_head, slot)` to its logical block ID so relative-position distance
    /// `p - (blk * 16 + (j & 15))` stays exact inside CUDA graphs.  When `hot_cap == 0` (default), stock dense
    /// attention runs unchanged.
    const long long* hot_eff_pos = nullptr;
    const int32_t* hot_slot_blk = nullptr;
    int hot_cap = 0;
    /// Chunked online-softmax BasinKV prefill (ink_attend_chunk()): keys/vals hold rows [chunk_start, chunk_end)
    /// at local indices 0..(chunk_end - chunk_start - 1), and chunk_ml ([rows * n_head * 2] floats) carries the
    /// running (m, l) state across chunks.  Leave null/false for stock dense attention (byte-identical path).
    float* chunk_ml = nullptr;
    int64_t chunk_start = 0;
    int64_t chunk_end = 0;
    bool chunk_first = false;
    bool chunk_last = false;
};
void ink_attend(const InkAttn& a, void* stream);
/// ink_attend() of a.rows tokens of different sequences: token t over keys[t] and vals[t] (a.keys and a.vals are not
/// read), at the position the card holds at a.at[2 t] (required), a.room the most rows any of them reads, and parts[t]
/// the value parts it has alone (ink_attend_parts() of its own room), which its join adds.  A token's scores and parts
/// do not change in a launch sized for more keys (the parts past its keys are zeros), so each gets its own launch's
/// bits.  No q8.
struct InkAttnRows {
    const uint16_t* keys[kInkRows] = {};
    const uint16_t* vals[kInkRows] = {};
    int parts[kInkRows] = {};
};
void ink_attend_rows(const InkAttn& a, const InkAttnRows& c, void* stream);
/// The value parts ink_attend() takes a token's keys in when its launch is sized for `last` rows (InkAttn::room with
/// the positions on the card, else pos + rows).
int ink_attend_parts(int n_head, int n_kv, int dim, int window, int64_t last);
/// ink_attend() of a prompt batch on the tensor cores, its scores never written out (FlashAttention-2's way): the
/// scores attend_batch() with an AttnBias makes, the weights rounded to halves for the values' product, then the gate
/// when a.gate is set.  Heads of 128 values, up to 4 on a key head, 16 relative values, positions on the host, no q8;
/// a card from Ampere on, or Turing with fp16 caches.  On HIP an RDNA4 card's matrix cores take 3 heads on a key head
/// and fp16 caches, their products split in halves (hi + lo, about float-exact), the weights too.  False, with nothing
/// launched, where it does not take them.
bool ink_attend_batch(const InkAttn& a, void* stream);
/// ink_attend_batch() with the rows a block of ink_flash_kernel (without LEAN) fixed: `tokens` 64, 48 or 32, which
/// change no bit (poly_ink_flash_test compares them); anything else, the size ink_flash_tokens() picks.  The other
/// kernels ink_attend_batch() may take ignore it.  CUDA and HIP only (Metal has its own ink_attend_batch()).
bool ink_attend_batch_rows(const InkAttn& a, void* stream, int tokens);
#if !defined(STRATA_GPU_METAL)
/// Chunked online-softmax attention over materialized FP16 KV rows [a.chunk_start, a.chunk_end) for BasinKV long
/// prefill (any a.rows >= 1; uses ink_fast_kernel on Ampere+ when eligible and a warp-level fallback otherwise).
void ink_attend_chunk(const InkAttn& a, void* stream);
#endif
/// The rows a block ink_flash_kernel takes for this call on the current card, by how its blocks fill the
/// multiprocessors' last wave: 64, 48 or 32 (STRATA_INK_FLASH_TOKENS=64/48/32 fixes it).  0 where the call goes
/// elsewhere: attend_batch(), Turing's kernel, LEAN (sm_80), STRATA_FAST_ATTN's kernel, HIP.
int ink_flash_tokens(const InkAttn& a);

/// An FP8 cache row's bytes.
inline size_t ink_kv8_row(int n_kv, int dim) { return (size_t) n_kv * dim + (size_t) n_kv * sizeof(float); }
/// A Q8_0 cache row's bytes (InkAttn::kvq8): n_kv * dim codes, then n_kv * dim / 32 half scales.
inline size_t ink_kvq8_row(int n_kv, int dim) { return (size_t) n_kv * dim + (size_t) n_kv * dim / 32 * sizeof(uint16_t); }
/// A Q4_0 cache row's bytes (InkAttn::kvq4): n_kv * dim / 2 code bytes, then n_kv * dim / 32 half scales.
inline size_t ink_kvq4_row(int n_kv, int dim) { return (size_t) n_kv * dim / 2 + (size_t) n_kv * dim / 32 * sizeof(uint16_t); }
/// Whether ink_attend_batch() runs here (FP8 caches need it: attend_batch() reads fp16 only).
bool ink_kv8_ok();

/// The floats of scratch ink_attend() needs for a token that reads up to `keys` keys.
size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys);

// ---- the DSpark drafter (Inkling2::guess_block()) ----

/// A row's position: what the card holds at at[2 * t] in a recorded launch, else pos0 + t.
struct DsPos {
    const long long* at = nullptr;
    long long pos0 = 0;
};
/// The target's four features of `rows` rows (tap + k * tap_stride, n values a row) mixed four ways: mix j =
/// rms(sum_k alpha[j][k] f_k) * norm[j]; mixes 0..2 to out (j * rows + t rows on), mix 3 to ring row pos % ring_rows.
struct DsMix {
    const float* tap = nullptr;
    size_t tap_stride = 0;
    const float* alpha = nullptr;   ///< [4][4], each row a softmax over the features
    const float* norm[4] = {};
    float* out = nullptr;
    float* ring = nullptr;
    int ring_rows = 0;
    DsPos pos;
};
void ds_mix(const DsMix& m, int n, int rows, float eps, void* stream);
/// Each head of 128 values of `rows` rows of x RMS-normed with w and rotated at its row's position (NeoX halves,
/// base theta): back into x, or with cache into its fp16 cell pos % cap (heads * 128 halves a cell), v's heads to
/// vcache's beside it.
/// With tags, tags[pos % cap] = pos for each row written to the caches.
void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, const DsPos& p, uint16_t* cache,
             int64_t cap, const float* v, uint16_t* vcache, void* stream, long long* tags = nullptr);
#if !defined(STRATA_GPU_METAL)
/// Fused ds_rope(q) and ds_rope(k, v) in one launch.
void ds_rope_qkv(float* q, float* k, const float* v, int heads, int kv_heads, int rows, const float* qw,
                 const float* kw, float eps, float theta, const DsPos& p, uint16_t* kcache, uint16_t* vcache,
                 int64_t cap, long long* tags, void* stream);
#endif
/// Each of `rows` query rows' heads (rows * heads / kv_heads at most 24) over the cache's positions [lo, p0 + rows),
/// all of them (no causal mask), p0 the position of row 0 (p): lo = p0 - window (0 at least), or 0 with window 0.
/// part: ds_attend_floats() floats of scratch.  With tags (ds_rope()'s), a cell that holds another position than the
/// one read is left out.
#if defined(STRATA_GPU_METAL)
void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
               const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out,
               void* stream);
void ds_attend_q8(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
                  const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out,
                  void* stream, void* q8);
#else
void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
               const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out,
               void* stream, void* q8 = nullptr);
#endif
size_t ds_attend_floats(int kv_heads);
/// g = silu(g) * u
void ds_swiglu(float* g, const float* u, size_t n, void* stream);
/// A block's inputs beside its first row: rows 1 .. rows - 1 of x (n values a row) = mask (or mask[(r-1)*n..] when
/// multi_mask is set); state[0, rank) = 0, *prev = *token, and ctx = ring row (p0 - 1) % ring_rows (n values), p0 the
/// position of row 0 (p).  rank <= n.
void ds_block_in(float* x, const float* mask, int n, int rows, const DsPos& p, const long long* token, float* state,
                 int rank, int32_t* prev, const float* ring, int ring_rows, float* ctx, void* stream,
                 bool multi_mask = false);
/// in = [state ; BF16 row *prev of w1] (rank values each)
void ds_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream);
/// The Markov head's step: raw = ctx_h + ctx_f + bias + sp (3 * rank); gate = sigmoid(raw[0:r]), state = gate *
/// state + (1 - gate) * tanh(raw[r:2r]), latent = tanh(raw[2r:3r]).
void ds_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const float* sp, float* state,
                    float* latent, int rank, void* stream);
#if !defined(STRATA_GPU_METAL)
/// Fused ds_markov_in + BF16 wsp GEMV + ds_markov_step (+ optional q8_1 quantization of latent) in one launch.
void ds_markov_fused(const float* state_in, const uint16_t* w1, const int32_t* prev, const uint16_t* wsp,
                     const float* ctx_h, const float* ctx_f, const float* bias, float* state_out, float* latent,
                     void* lat_q8, int rank, void* stream);
#endif
// ---- the DFlash2 drafter (a --draft-model file with a candidate selector; Inkling2::ds_block2()) ----
/// out[t] = the four features of row t side by side (tap k at tap + k * stride, n values a row): 4 * n values a row.
void ds2_cat(const float* tap, size_t stride, int n, int rows, float* out, void* stream);
/// Rows 1 .. rows - 1 of x (n values a row) = mask.
void ds2_block_in(float* x, const float* mask, int n, int rows, void* stream);
/// One side (0 before the layer's work, 1 after) of the two-tap dynamic grouped convolution over a block's `rows` rows:
/// out[t] = acc[t] (none: 0) + sum over taps j <= t of (base[side][j] + dyn[t][side][j][channel / group]) * hidden[t - j].
/// base: [2][taps][n] floats; dyn: a row of dyn_row = 2 * taps * n / group floats a row.  acc and out may be one.
void ds2_conv(const float* hidden, const float* dyn, int dyn_row, const float* base, int side, int taps, int group,
              int n, int rows, const float* acc, float* out, void* stream);
/// The 16 largest of the first n_valid logits of each of `rows` rows (stride apart), descending, into idx and val
/// (16 a row).
constexpr int kDs2TopKSplits = 32;   // splits of the vocabulary per row in ds2_topk()
void ds2_topk(const float* logits, size_t stride, int n_valid, int rows, int32_t* idx, float* val, int32_t* pidx,
              float* pval, void* stream);
/// ds2_topk() from the head copy's approximate scores (ds_head_base()'s: rows of n_pad copy-row scores) instead of the
/// exact logits: the best approximate rows are scored exactly from the Q8_0/Q4_K/Q5_K head ([n_tok][2304]) and the
/// q8_1 rows hq.  With shortlist, screen slot s maps to real token shortlist[s] (s < n_tok).
void ds2_screen_topk(const float* approx, int64_t n_pad, int64_t n_tok, int rows, const void* hq, const void* head,
                     int32_t* idx, float* val, int32_t* pidx, float* pval, void* stream, uint32_t head_type = 8u,
                     const int32_t* shortlist = nullptr);
/// The selector's walk over `steps` (at most 7) mask rows: draft s is the best of row s's 16 candidates by cap tanh((logit
/// + prev_cb[previous token] . gate[s] . succ_cb[candidate]) / cap), the previous token of the first the anchor
/// (*anchor); BF16 codebooks [vocabulary][rank], gate steps x rank floats.  The pick and its softmax probability over
/// the 16 into out.
void ds2_select(const int32_t* idx, const float* val, const float* gate, int rank, const uint16_t* prev_cb,
                const uint16_t* succ_cb, int steps, const long long* anchor, float cap, int n_tok, Likeliest* out,
                void* stream);
/// Single-sync verify+draft bridge: compares greedy picks[0..t-2] against win_tok[1..t-1] on GPU, writes next_pos + j
/// into ds_at[2*j] and anchor = picks[right].token into ds_at[2*max_rows], and dequantizes row `anchor` of tok_embd
/// (F32/F16/BF16/Q8_0/Q4_K/Q5_K) directly into out_y[0..n_embd-1].
void ds_accept_embed(const Likeliest* picks, const int32_t* win_tok, int t, int64_t pos0, int max_rows,
                     long long* ds_at, const void* tok_embd, uint32_t tok_type, int n_embd, int n_vocab,
                     float* out_y, void* stream);
/// A draft's pick from its scores cap tanh((base + fy + fb) / cap) over the first n_keep tokens: the lowest id of the
/// largest and its softmax probability into out, the id into prev too.  scratch: ds_pick_floats() floats.
void ds_pick(const float* base, const float* fy, const float* fb, int n_keep, float cap, float* scratch, Likeliest* out,
             int32_t* prev, void* stream);
size_t ds_pick_floats();
/// Q8_0 block b of each of n_rows rows of `blocks` blocks (fold), from the 32 rows of ft (ft[k][v], k < 32).
void ds_fold_q8(const float* ft, int n_rows, int blocks, int b, void* fold, void* stream);

/// The Markov head's pick screened by 2-bit copies of its rows: draft i's scores cap tanh((head_v . h_i + fold_v .
/// lat_i + fold_b[v]) / cap) over v < n_rows are scored from the copies, the rows near the best exactly (from head and
/// fold, Q8_0/Q4_K/Q5_K [vocabulary][2304] and Q8_0 [vocabulary][256]), and the exact best is the pick: the full head's
/// whenever that row is among the ones scored exactly.  Its probability counts the rows not scored exactly at their
/// copies' scores.
struct DsScreen {
    const void* head = nullptr;
    const void* fold = nullptr;
    const float* fold_b = nullptr;
    const float* fold_bp = nullptr;   ///< fold_b in the copies' row order (ds_screen_order())
    const void* head_sc = nullptr;    ///< the copies (ds_screen_pack())
    const void* fold_sc = nullptr;
    int64_t n_rows = 0;
    float cap = 30.f;
    uint32_t head_type = 8;           ///< 8: Q8_0, 12: Q4_K (CUDA/HIP), 13: Q5_K
};
/// Whether a model of this width and Markov rank can screen (the kernels are built for 2,304 and 256).
bool ds_screens(int n_embd, int rank);
size_t ds_screen_bytes(int n_in, int64_t n_rows);
/// The copy of n_rows rows (Q8_0, Q4_K, or Q5_K) of n_in (2,304 or 256) values; it has ds_screen_rows() rows.
/// With shortlist, copy slot s packs row shortlist[s] of w.
void ds_screen_pack(const void* w, int n_in, int64_t n_rows, void* copy, void* stream, uint32_t type = 8,
                    const int32_t* shortlist = nullptr);
int64_t ds_screen_rows(int64_t n_rows);
/// by_row (ds_screen_rows() floats) = by_token in the copies' row order
void ds_screen_order(const float* by_token, int64_t n_rows, float* by_row, void* stream);
/// The bytes of scratch ds_head_pick() takes.
size_t ds_screen_scratch_bytes(int64_t n_rows);
/// The head copy's scores of the `rows` (1 .. 7) q8_1 rows of hq into approx (rows x ds_screen_rows() floats), once
/// for a block.
void ds_head_base(const DsScreen& h, const void* hq, int rows, float* approx, void* stream);
/// Guess i: from hq's row i, the q8_1 latent latq and approx (ds_head_base()'s), the pick and its probability into
/// *out, the pick into *prev.
void ds_head_pick(const DsScreen& h, const void* hq, const void* latq, const float* approx, int i, void* scratch,
                  int32_t* prev, Likeliest* out, void* stream);

}  // namespace strata::poly

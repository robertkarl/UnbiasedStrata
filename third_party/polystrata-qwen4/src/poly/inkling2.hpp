// src/poly/inkling2.hpp - Thinking Machines' Inkling 2 with a looped core (llama.cpp architecture "inkling2_loop"):
// Inkling 2 Mini.  Unsloth's top-level files (architecture "inkling2") are the same weights under other names; the
// engine reads them through tensor_alias(), meta_alias() and msg_query() (inkling2.cpp).
//
// 24 layers of weights make 48 layer applications: the layers before the core run once, the core's run
// loop.count times, each pass from the output of the layers before it, and the layers after it once.  A layer of a
// later pass mixes messages from the pass before into its inputs through small gated controllers.  Every application
// has attention rows and convolution state of its own (a "slot"); the routed experts are the layer's, whatever the
// pass.
//
// A layer: attention with no rotary embedding (a learned bias by distance and a sink term in the softmax), short
// causal convolutions over K, V, the attention's output and the FFN's, and routed experts with the SiTU activation.
// Every block_size layers start a new residual stream; a layer's inputs are a learned mix of the streams so far.
// Most layers attend a window of the last tokens, a few all of them.
#pragma once

#include "basinkv.hpp"
#include "engine.hpp"
#include "inkling2_kernels.hpp"

namespace strata::poly {

class Inkling2 final : public Engine {
public:
    Inkling2();
    ~Inkling2() override;
    int unpadded_vocab() const override { return n_unpadded_ > 0 ? n_unpadded_ : n_vocab_; }
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    // pictures (inkling2_pictures.cpp): a picture's rows go in a call of their own, and skip the token norm
    bool sees() const override { return true; }
    int64_t whole(int64_t at, int64_t m) const override;
    bool can_fuse_draft() const override;
    int draft_block_cap() const override;
    bool card_cache_bias() const override { return true; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    const Names* tensor_alias(const char* name) const override;
    const Names* meta_alias(const char* key) const override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void alloc_caches() override;
    void assign_scratch() override;
    // A call of a few tokens keeps a scratch of its own, and a prompt batch's is lent to the expert cache between
    // prompts (Engine::use_scratch()); the drafter's features are strided by the layout's rows (buf_rows_).  Not on
    // ROCm on Linux, nor where nothing would be lent: the experts frozen, or every one of them in VRAM (inkling2.cpp).
    bool scratch_layouts() const override;
    bool scores_apart() const;   ///< the attention's scores outside the scratch, for its two layouts to share
    bool every_expert_fits() const;
    int widest() const override;
    int streams() const override { return 1; }
    void reset_call() override;
    void on_reset() override;
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    bool can_record(int n) const override;
    void on_before_capture() override;
    void on_end_capture() override;
    void on_graph_launch() override;
    void clear_arch_graphs() override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    int next_layer(int il) override;
    bool can_defer_step(int il) const override;
    int current_pass() const override { return pass_; }
    void apply_deferred(int prev_il, int prev_pass, int cur_il, const float* def, int n) override;
#if !defined(STRATA_GPU_METAL)
    void bell_apply_deferred(int prev_il, int prev_pass, int cur_il, int n) override;
#endif
#if defined(STRATA_GPU_METAL)
    // On Metal with interval hazard tracking & ICB replay, encode all layers in one CB without splitting.
    int whole_first_layers() const override { return 0; }
#else
    // a layer is some 20 launches: the card has 4 layers' work while the host launches the other 44
    int whole_first_layers() const override { return 4; }
#endif
    // its kernels in inkling2.cu wait for the launch before them in pdl_wait()
    bool whole_pdl() const override { return true; }
#if defined(STRATA_USE_HIP)
    // On AMD a token's layers recorded one by one (some experts outside VRAM) took longer than the launches alone:
    // RX 9070 XT, IQ4_NL, 41.4 against 44.2 tokens/s after 302.  The whole pass's recording is kept.
    bool layer_records() const override { return false; }
#endif
    int head_key(int il, int n) const override;
    int tail_key(int il, int n) const override;
    // step()'s rows in one head: the products, mixes, norms, controllers and router for all of them, and what reads or
    // writes a sequence's convolution states, attention caches or position a row at a time, the row's own sequence's
    // (run_slot()).  The tail's convolution of the experts' sum is a row's own state too.
    bool batch_heads() const override { return true; }
    bool tail_by_rows() const override { return true; }
    bool reads_by_layer() const override { return false; }
    bool trims_stage() const override { return true; }
    // A call's residual streams and the core's bank from one layer run to the next: read() takes the calls through
    // the runs a group at a time.  With the drafter, its taps of three runs and the final normed state too, which
    // ds_commit() reads at the call's last layer run (ds_tap_'s four blocks).
    int carry_rows() const override { return kBlocks + 2 + (has_draft() ? kDsTaps : 0) + (loopcd_hidden_ != 0.f ? 2 : 0); }
    void carry_at(float* at) override;
    float* carried(int i) override;
    void save_run(int il, int64_t pos, uint8_t* dst) override;
    void output_rows(int first, int rows, float* h) override;
    void finish_logits(float* logits, int rows) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void route_cached(const Layer& L, int il, const float* logits, int32_t token, int* ids, float* w,
                      float* tmp) override;
    void slots_moved() override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;

private:
    static constexpr int kCtrl = 4;     ///< a looped layer's controllers: Q, K, V and the FFN
    static constexpr int kBlocks = 4;   ///< the most residual streams before the current one

    /// A loop controller: [normed input | normed message] down to the gate's rank, and its gain and forget gates.
    struct Ctrl {
        Dev down, gain, forget;
    };
    /// A layer's weights beside the ones every architecture has (Layer).
    struct Block {
        bool swa = false;   ///< attends the window; else every token so far
        int extent = 0;     ///< the distances its bias table has
        Dev wq, wk, wv, wo, gate, rel, sink;
        Dev q_clip, rel_bias, rel_clip;
        Dev k_conv, v_conv, a_conv, f_conv;
        Dev attn_norm;                       ///< a window layer's
        Dev q_norm, k_norm, v_norm;          ///< a full layer's
        Dev k_dyn, v_dyn;                    ///< a full layer's convolution taps by the input
        Dev attn_query, ffn_query;           ///< the mixes over the residual streams
        Dev ffn_norm;
        // a core layer's
        Dev msg_query;
        Ctrl ctrl[kCtrl];
        // routed experts: the bias their pick adds to the gates
        std::vector<float> probs_b;
        Dev probs_b_dev;
    };
    /// What one application of a layer keeps of the sequence.
    struct Slot {
        int il = 0;
        uint16_t* keys = nullptr;   ///< fp16, n_kv * head_dim a row: a row a position, or a window layer's ring
        uint16_t* vals = nullptr;
        float* past = nullptr;      ///< the convolutions' last inputs: K, V, the attention's output, the FFN's
    };

    int slot_of(int il, int pass) const {
        return pass == 0 ? il : n_layer_ + (pass - 1) * (core_end_ - core_start_) + (il - core_start_);
    }
    /// The pass layer il's application under way is of: the core's pass_, and 0 outside the core.
    int pass_of(int il) const { return il >= core_start_ && il < core_end_ ? pass_ : 0; }
    size_t past_floats() const { return (size_t) (taps_ - 1) * (2 * (size_t) n_kv_ * head_dim_ + 2 * (size_t) n_embd_); }
    float* past_k(const Slot& s) const { return s.past; }
    float* past_v(const Slot& s) const { return s.past + (size_t) (taps_ - 1) * n_kv_ * head_dim_; }
    float* past_a(const Slot& s) const { return s.past + (size_t) (taps_ - 1) * 2 * n_kv_ * head_dim_; }
    float* past_f(const Slot& s) const { return past_a(s) + (size_t) (taps_ - 1) * n_embd_; }
    /// Where a window's first snapshot of the state at `past` goes (snap_at_ at its place in state_), or null.
    float* snap_of(const float* past) const { return snap_bits_ ? snap_at_ + (past - state_) : nullptr; }
    InkStates streams_of(int blocks, size_t at) const;
    /// The slot of layer il's application under way: row i's own sequence's among step()'s rows (rows_of_), else the
    /// bound sequence's.
    Slot run_slot(int il, int i) const;
    /// Launches on side_ from here run beside the stream's, after what the stream has so far.
    void fork();
    /// The stream waits for what side_ has.
    void join();
    void control(const float* cur, const float* msg, const Ctrl& c, float* out, int n);
#if defined(STRATA_USE_HIP)
    bool up_gate_ok(const Ctrl& c, int n) const;
#endif
    bool control3(const float* const* cur, float* const* msg, const Ctrl* c, float* const* out, int n);
    bool project(const Block& B, const float* const* x, int n, bool quantized = false, bool* extras = nullptr);
    bool control_ffn(const float* msg, const Ctrl& c, const Block& B, int rows);
    bool control_ffn_row(const float* msg, const Ctrl& c, const Block& B, int row);
    void guess_block(int32_t token) override;
    bool own_blocks() const override { return has_draft(); }
    bool fuse_draft_after_window(const int32_t* w, int t) override;
    // only where moe_card() and layer_tail() are recorded together (whole_rec_), and not with the doorbell, whose
    // experts' sum comes in after the card's
    bool moe_sum_later(int n) const override { return n >= 1 && n <= kConvFew && whole_rec_ && !bell_ && !rows_of_; }
    bool bells() const override { return true; }
    // follow()'s half-life: 32 tokens, not 128.  Replayed on routing traces of 18 answers (code, chat and prose
    // after 2K-32K prompts, 512 tokens each, IQ4_NL on an 8 GB RTX 2070), the experts found in VRAM went from 80.7%
    // to 82.3% at 2 swaps a token instead of 0.6: an answer moves from topic to topic faster than 128 tokens follow.
    // STRATA_SWAP_HALF=N sets it (128 is main's).
    int swap_half() const override;
    // 128 uploads at a time, not 64.  After a long read the cache has hundreds of empty slots (740 of 860 after
    // 32K tokens of IQ4_NL on an 8 GB card), which follow() fills first, as many a token as uploads are free: 64 a
    // token used about half the bus while the first tokens ran mostly on the CPU.  Trades in an answer stay at 1-2 a
    // token, so this only fills the cache sooner after a read.  --expert-swaps N sets it.
#if defined(STRATA_GPU_METAL)
    int default_swaps() const override { return 64; }   // Metal's arena holds back their bytes (fill_expert_cache())
#else
    int default_swaps() const override { return 128; }
#endif
#if defined(STRATA_USE_HIP)
    // the shared expert is one memset (moe_shared()), and a graph launch a layer for it cost an RX 9070 XT's host
    // more than the memset: with experts on the CPU and no doorbell a token's layers are launched one by one
    bool shared_recorded() const override { return false; }
#endif
    // routed on the card in that recording: the host reads neither
    bool router_rows_to_host(int) const override { return !whole_rec_; }
    // Both GGUFs' routers are F32 of BF16 values: as BF16 a token reads half of their bytes, the same scores
    // (gemv_bf16() is gemv_f32()'s sums, a prompt batch's gemm_f32() takes them widened).  Idea: merbanan's Strata
    // branch inkling2-turing.
    bool router_bf16() const override { return true; }
    void copy_rows(const float* from, float* to, int n);
    void tail_rows(int il, int n);
    /// The application of layer il in pass `pass`, in the order a token runs them.
    int visit_of(int il, int pass) const {
        const int core = core_end_ - core_start_;
        return il < core_start_ ? il : il < core_end_ ? core_start_ + pass * core + il - core_start_
                                                       : il + (n_pass_ - 1) * core;
    }
    Dev msg_query(int il);
    void ds_open();
    void ds_load();
    void ds_load_single_sync();
    void ds_commit(int n);
    void ds_fold();
    void ds_block(int nb, bool from_gpu = false);
    void ds_load2();
    void ds_commit2(int n);
    void ds_block2(int nb, bool from_gpu = false);
    DsScreen ds_screen() const;
    template <class F> void window_runs(int64_t pos, F&& f) const;

    std::vector<Block> blocks_;   ///< one a layer
    std::vector<Slot> slots_;     ///< one an application of a layer
    std::vector<bool> swa_;       ///< a layer attends the window
    Dev tok_norm_, out_query_;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rel_ = 0, taps_ = 0, blk_ = 0;
    int window_ = 0, ring_ = 0, keep_ = 0;
    int core_start_ = 0, core_end_ = 0, n_pass_ = 1, rank_ = 0;
    int n_unpadded_ = 0;
    float qk_clip_ = 0, rel_clip_ = 0, log_alpha_ = 0, log_floor_ = 1, softcap_ = 0;
    float w_scale_ = 0;
    float* cache_b_ = nullptr;   ///< --cache-bias: each layer's pick bias for the card (slots_moved())
    void route_by(const float* logits, const float* bias, int* ids, float* w, float* probs) const;
    void cached_bias(const Layer& L, int il, float* b) const;
    uint32_t attn_type_ = 0;   ///< --attn-requant's type for the attention's matrices; 0: the file's
    bool unsloth_ = false;     ///< an "inkling2" file: block_count counts applications, the loop's names are Unsloth's
    bool ctrl_bf16_ = false;   ///< --loop-bf16: the loop controllers' matrices in BF16
    bool kv8_ = false;         ///< the attention caches in FP8 E4M3 (load_geometry()); else fp16
    bool kvq8_ = false;        ///< the attention caches in Q8_0 (load_geometry(), --kv q8_0)
    bool kvq4_ = false;        ///< the attention caches in Q4_0 (load_geometry(), --kv q4_0)
    bool int8_dot_ = false;    ///< STRATA_KV_INT8: long rows' scores by __dp4a on the Q8_0 caches (InkAttn::int8_dot)
    size_t kv_row() const {
        return kv8_    ? ink_kv8_row(n_kv_, head_dim_)
               : kvq8_ ? ink_kvq8_row(n_kv_, head_dim_)
               : kvq4_ ? ink_kvq4_row(n_kv_, head_dim_)
                       : (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    }
    int pass_ = 0;   ///< the core's pass the call under way is in
    int attn_mixed_il_ = -1;   ///< layer whose attn ink_mix_norm was folded into the previous tail
    int attn_mixed_pass_ = 0;
    struct PendingConv {
        const float* x = nullptr;
        float* state = nullptr;
        float* snap = nullptr;
        int rows = 0;
    } pending_aconv_{}, pending_fconv_{};
    void flush_pending_convs();
    // The DSpark drafter (--draft-model, a file of architecture dflash): three dense layers over a block of the
    // anchor token and mask rows, reading keys and values made from four of the target's features of every position
    // it ran (the inputs of three layer runs and the final normed state), then a recurrent Markov head over the
    // target's output matrix.  guess_block() runs it; the target checks every guess (window()).
    struct DsLayer {
        Dev wq, wk, wv, wo, k_ctx, v_ctx, gate, up, down;
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *dflare = nullptr, *q_norm = nullptr,
                    *k_norm = nullptr, *k_ctx_norm = nullptr;
        bool swa = false;
        uint16_t *keys = nullptr, *vals = nullptr;   ///< fp16, n_kv * head_dim a cell, position p at cell p % cap
        long long* tags = nullptr;   ///< a window layer's: the position each cell holds (-1: none)
        int64_t cap = 0;
        // DFlash2's (ds2_): the two-tap dynamic convolutions around the attention and the MLP: a [2][taps][n_embd]
        // base and the projection of the layer's normed input to the [2][taps][groups] dynamic part
        Dev a_proj, f_proj;
        const float *a_base = nullptr, *f_base = nullptr;
    };
    // DFlash2 (--draft-model of an incoai/Inkling-2-Mini-DFlash2 GGUF or strata-dflash2-q1 safetensors: a `dflash`
    // drafter with a candidate selector instead of the Markov head): the same layers and caches and the same four
    // features, fused by one matrix, with convolutions around each layer's work and a selector that walks the top 16
    // candidates of each mask row.  Set by ds_open() from the file's tensors; DSpark files never touch the ds2_ members.
    struct DsSafeTensors;
    bool has_draft() const { return ds_file_ != nullptr || ds_st_ != nullptr; }
    bool ds2_ = false;
    bool ds_new_dspark_ = false;   ///< new ISTA-DASLab DSpark GGUF (pre-folded markov_w2, per-layer ctx_mix/ctx_norm)
    bool ds_mask_multi_ = false;   ///< mask_embd.weight holds ds_block_ - 1 distinct rows (one per draft slot)
    int ds2_taps_ = 0, ds2_group_ = 0, ds2_topk_ = 0, ds2_mask_id_ = -1;
    bool ds2_mask_ready_ = false;
    Dev ds2_fc_, ds2_sel_h_;
    const float* ds2_enc_norm_ = nullptr;
    uint16_t *ds2_prev_cb_ = nullptr, *ds2_succ_cb_ = nullptr;   ///< the selector's BF16 codebooks [vocabulary][rank]
    int32_t* ds2_shortlist_ = nullptr;   ///< optional vocabulary shortlist IDs on device (STRATA_DS2_SHORTLIST)
    int64_t ds2_short_n_ = 0;
    float *ds2_cat_ = nullptr, *ds2_enc_ = nullptr, *ds2_dyn_ = nullptr, *ds2_cv_ = nullptr, *ds2_gate_ = nullptr,
          *ds2_tkv_ = nullptr;
    int32_t* ds2_tki_ = nullptr;
    int32_t* ds2_ptki_ = nullptr;   ///< ds2_topk()'s per-split candidates
    float* ds2_ptkv_ = nullptr;
    static constexpr int kDsRing = 16;  ///< positions whose Markov-head context ds_ring_ keeps
    static constexpr int kDsRows = 8;    ///< a block's rows at most
    std::unique_ptr<Shards> ds_file_;
    std::unique_ptr<DsSafeTensors> ds_st_;
    std::vector<DsLayer> ds_;
    int ds_block_ = 0, ds_window_ = 0, ds_ff_ = 0, ds_rank_ = 0, ds_visit_[3] = {};
    bool ds2_screen_ = false;   ///< the DFlash2 head scored from the 2-bit copies, the best rows exactly (ds2_screen_topk())
    int ds_heads_ = 0;   ///< the drafter's query heads (its own: 32 for Inkling 2 Mini DFlash2, the target's 24 differ)
    float ds_theta_ = 0, ds_eps_ = 0, ds_cap_ = 0;
    float *ds_alpha_ = nullptr, *ds_mask_ = nullptr, *ds_norm_ = nullptr, *ds_mnorm_ = nullptr, *ds_jb_ = nullptr,
          *ds_ob_ = nullptr, *ds_wt_ = nullptr, *ds_fold_b_ = nullptr, *ds_ring_ = nullptr, *h_ds_row_ = nullptr;
    uint16_t* ds_w1_ = nullptr;   ///< the Markov head's token rows, BF16 [vocabulary][rank]
    Dev ds_wsp_, ds_wh_, ds_wf_, ds_fold_;
    // the screen of the pick (ds_screen()): 2-bit copies of the output matrix's rows and the fold's, where the output
    // matrix is Q8_0; null: every guess reads both whole
    void *ds_head_sc_ = nullptr, *ds_fold_sc_ = nullptr;
    float* ds_fold_bp_ = nullptr;
    // a block's first position and the ones after it (at[2 t]), then its anchor token (at[2 kDsRows]): read on the
    // card, so that a block's launches are recorded once for its length (ds_graph_)
    long long *ds_at_ = nullptr, *h_ds_at_ = nullptr;
    void* ds_graph_[kDsRows + 1] = {};
    void* ds_fused_graph_[kDsRows + 1] = {};
    Dev ds_tok_embd_;                      ///< optional device copy of token_embd for single-sync verify+draft
    int32_t *ds_win_tok_ = nullptr, *h_ds_win_tok_ = nullptr;
    int32_t* ds_prev_ = nullptr;
    Likeliest* ds_pick_ = nullptr;
    float *ds_tap_ = nullptr, *ds_mix_ = nullptr, *ds_k_ = nullptr, *ds_v_ = nullptr, *ds_x_ = nullptr,
          *ds_y_ = nullptr, *ds_q_ = nullptr, *ds_att_ = nullptr, *ds_g_ = nullptr, *ds_u_ = nullptr, *ds_h_ = nullptr,
          *ds_base_ = nullptr, *ds_z_ = nullptr, *ds_fy_ = nullptr, *ds_part_ = nullptr, *ds_ctxh_ = nullptr,
          *ds_ctxf_ = nullptr, *ds_in_ = nullptr, *ds_sp_ = nullptr, *ds_state_ = nullptr, *ds_lat_ = nullptr,
          *ds_frc_ = nullptr, *ds_approx_ = nullptr, *ds_hscr_ = nullptr;
    void *ds_yq_ = nullptr, *ds_hq_ = nullptr, *ds_latq_ = nullptr, *ds_gq_ = nullptr;
    void* side_ = nullptr;                             ///< fork()'s stream
    void *side_go_ = nullptr, *side_done_ = nullptr;   ///< its fork and its join

    // device scratch, a row a token
    float* bl_[kBlocks] = {};   ///< the residual streams the blocks started from
    float *bank_ = nullptr, *bank_out_ = nullptr;
    float* home_[kBlocks + 2] = {};   ///< bl_, bank_ and bank_out_ in the scratch, where carry_at(nullptr) puts them
    float* ds_home_ = nullptr;         ///< ds_tap_ in the scratch, likewise
    static constexpr int kDsTaps = 4;  ///< ds_tap_'s blocks of rows_ rows: three layer runs' inputs, the final state
    void save_slots(int il, int pass, int64_t pos, uint8_t* dst);
    float* in_[3] = {};
    float* xin_[3] = {};
    float* msg_[kCtrl] = {};
    std::vector<float*> msgs_;   ///< a later pass's messages of every core layer, kCtrl a layer, a token's
    float *cat_ = nullptr, *ch_ = nullptr, *gain_ = nullptr, *forget_ = nullptr, *mixf_ = nullptr;
    float *cat3_[3] = {}, *ch3_[3] = {}, *gain3_[3] = {}, *forget3_[3] = {};   ///< control3()'s, kStageRows rows
    void* xq3_[3] = {};   ///< project()'s quantized inputs, a token's
    void* xqo_ = nullptr;   ///< a token's attention output quantized for the output product
    float *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *vraw_ = nullptr, *v_ = nullptr, *rr_ = nullptr,
          *sink_ = nullptr, *gate_ = nullptr, *kdyn_ = nullptr, *vdyn_ = nullptr, *att_ = nullptr, *aoraw_ = nullptr,
          *fc_ = nullptr, *score_ = nullptr, *zeros_ = nullptr, *awork_ = nullptr;
    size_t score_n_ = 0;
    static constexpr int64_t kKvq8WorkRows = 4096;   ///< the rows of a Q8_0 cache attend_batch() dequantizes at once
    float* kvw_ = nullptr;                           ///< their halves, keys then values (kvq8_)
    size_t kvw_halves_ = 0;
    float* scores_ = nullptr;   ///< score_ where it is apart from the scratch (scores_apart())
    // Optional LoopCD-Hidden (--loopcd-hidden / STRATA_INK_LOOPCD_HIDDEN): extrapolate pass-1 -> final-pass state
    float loopcd_hidden_ = 0.f;
    float *cd_h1_ = nullptr, *cd_bl2_ = nullptr;
    float* cd_home_[2] = {};
    // Expert Deferral policy for looped core & residual blocks (STRATA_DEFER_SCOPE, STRATA_DEFER_INJECT)
    enum class DeferScope { kSamePass = 0, kBlock = 1, kPost = 2, kNoLoop = 3, kAll = 4 };
    DeferScope defer_scope_ = DeferScope::kSamePass;
    bool defer_inject_fo_ = false;
    float* defer_target(int cur_il, int cur_pass) const;
    // Opt-in BasinKV sparse KV-cache offload & lookahead prefetch (--basinkv) for global full-attention slots
    bool basinkv_on() const noexcept { return opt_.basinkv; }
    std::unique_ptr<BasinKvPool> basinkv_;
    std::vector<int32_t> basin_layer_of_;   ///< slots_ index -> BasinKvPool layer index (-1 for SWA slots)
    uint16_t* basin_stage_k_ = nullptr;     ///< fixed-size F16 NHD chunk stage for BasinKV long prefill
    uint16_t* basin_stage_v_ = nullptr;
    float* basin_ml_ = nullptr;             ///< [rows_ * n_head_ * 2] online-softmax (m, l) scratch
    int32_t basin_stage_rows_ = 0;
};

}  // namespace strata::poly

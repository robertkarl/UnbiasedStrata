// src/poly/qwen4.cpp - Qwen4 MoE (llama.cpp architecture "qwen4exp") forward pass, QSA indexer, PLE engram, and 4-stream MTP.
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
#include "qwen4.hpp"

#include "draft_head_q4.hpp"
#include "fattn.hpp"
#include "gguf_types.hpp"
#include "mmq.hpp"
#include "q35_scratch_arena.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/runtime.hpp"
#endif
#ifdef STRATA_POLY_GDN_MMA
#include "gdn_mma.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::poly {
namespace {

constexpr int kConv = 4;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

}  // namespace

void Qwen4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    const int n_extra = loop_on() ? (loop_n_pass_ - 1) * (loop_core_end_ - loop_core_start_) : 0;
    slots_.assign(layers_.size() + (size_t) n_extra, CacheSlot{});
    for (int il = 0; il < (int) layers_.size(); ++il) {
        slots_[(size_t) il].il = il;
        slots_[(size_t) il].pass = 0;
    }
    if (loop_on()) {
        for (int p = 1; p < loop_n_pass_; ++p) {
            for (int il = loop_core_start_; il < loop_core_end_; ++il) {
                CacheSlot& S = slots_[(size_t) slot_of(il, p)];
                S.il = il;
                S.pass = p;
            }
        }
    }
    n_gdn_ = n_attn_ = n_qsa_ = 0;
    n_gdn_slots_ = n_attn_slots_ = n_qsa_slots_ = 0;
    extra_bytes_ = 0;
    ple_extra_off_ = 0;
    out_hc_ = {};
    d_hc_head_ = {};
    head2_ = nullptr;
    head2_scratch_ = nullptr;
    head2_rows_ = 0;
    mtp_dvocab_ = nullptr;
    mtp_head_q4_ = nullptr;
    mtp_head_q4_act_ = nullptr;
    mtp_head_sub_ = nullptr;
    mtp_head_rows_ = 0;
    full_snaps_ = false;
    pass_ = 0;
}

Qwen4::~Qwen4() {
    stop_ple_warmer();
    if (bell_pending_) bell_unwind();
    if (st_) cudaStreamSynchronize(cs(st_));
#if !defined(STRATA_GPU_METAL)
    // the reads' landing places go before the reader, each queue on its own (a throw from one does not skip the other)
    try {
        ple_drain_ahead();
    } catch (...) {
    }
    try {
        if (ple_reader_) ple_prompt_drain(INT64_MAX);
    } catch (...) {
    }
    if (ple_reader_ && ple_reader_->is_open()) {   // the n-gram reads, reported the way Flash Next reports its own
        const auto s = ple_reader_->snapshot();
        std::fprintf(stderr,
                     "strata-poly: qwen4: PLE table: %llu rows asked, %llu from the row cache, %llu SSD reads of "
                     "%llu bytes, collect waited %.1f ms\n",
                     (unsigned long long) s.requests, (unsigned long long) s.cache_hits, (unsigned long long) s.reads,
                     (unsigned long long) s.bytes, s.wait_us / 1000.0);
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (prev_b6_rows_ >= 0) kernels::native_mmvq_set_b6_rows(prev_b6_rows_);
#endif
    if (df2_ && df2_->rounds > 0) {
        if (df2_->ms_gpu > 0.0) {
            std::fprintf(stderr,
                         "strata-poly: DFlash2 stats: %lld rounds, %.3f ms/round wall (%.3f ms/round gpu, %.1f ms ctx)\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds,
                         df2_->ms_gpu / (double) df2_->rounds, df2_->ms_ctx);
        } else {
            std::fprintf(stderr,
                         "strata-poly: DFlash2 stats: %lld rounds, %.3f ms/round wall (%.1f ms ctx)\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds, df2_->ms_ctx);
        }
    }
    if (ev_df2_tap_) cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
    df2_.reset();
    basinkv_.reset();
    if (ple_stream_) cudaStreamSynchronize(cs(ple_stream_));
    if (ev_ple_) cudaEventDestroy((cudaEvent_t) ev_ple_);
    if (ple_stream_) cudaStreamDestroy(cs(ple_stream_));
    if (kv_stream_) cudaStreamSynchronize(cs(kv_stream_));
    for (int i = 0; i < 2; ++i) {
        if (kv_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_ev_[i]);
        if (kv_use_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_use_ev_[i]);
    }
    if (kv_store_ev_) cudaEventDestroy((cudaEvent_t) kv_store_ev_);
    if (kv_stream_) cudaStreamDestroy(cs(kv_stream_));
}

void Qwen4::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("the Qwen4 draft block is not a full-attention/QSA layer; --no-draft loads the model without it");
}

void Qwen4::load_geometry() {
    check_tu_abi("qwen4");
    gdn_mma_.capture_request();
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported qwen4exp model: ") + what);
    };

    hc_ = shape_i("hyper_connection.count");
    hc_lr_ = shape_i("hyper_connection.low_rank");
    need(hc_ >= 1 && hc_ <= 8, "hyper_connection.count must be in [1, 8]");
    need(hc_lr_ > 0, "bad hyper_connection.low_rank");
    hc_dim_ = hc_ * n_embd_;

    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    if (codes_read() && (n_kv_ * head_dim_) % 32 != 0)
        throw std::runtime_error("--kv " + std::string(opt_.kv_format == KvFmt::kQ4_0 ? "q4_0" : "q8_0") +
                                 " needs n_kv*head_dim to be a multiple of 32; got " + std::to_string(n_kv_ * head_dim_));
    if (nvfp4_kv()) {
#if defined(STRATA_GPU_METAL)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ GPU; it is not supported on Metal");
#elif defined(STRATA_USE_HIP)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ GPU; it is not supported on AMD HIP");
#elif defined(STRATA_GPU_SYCL)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ GPU; it is not supported on Intel SYCL");
#else
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_) != cudaSuccess)
            throw std::runtime_error("--kv nvfp4: failed to query CUDA compute capability on device " +
                                     std::to_string(device_));
        if (major < 8)
            throw std::runtime_error("--kv nvfp4 requires an NVIDIA Ampere or newer GPU (SM80+); device " +
                                     std::to_string(device_) + " is SM " + std::to_string(major) + "." +
                                     std::to_string(minor));
        if (head_dim_ <= 0 || head_dim_ > 256 || (head_dim_ % kKvNvfp4Group) != 0)
            throw std::runtime_error("--kv nvfp4 requires head_dim to be a multiple of 16 up to 256; got " +
                                     std::to_string(head_dim_));
        if (n_kv_ <= 0 || (n_head_ % n_kv_) != 0 || (n_head_ / n_kv_) > 16)
            throw std::runtime_error("--kv nvfp4 requires GQA group size in [1, 16]; got " +
                                     std::to_string(n_head_) + " / " + std::to_string(n_kv_));
#endif
    }
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : head_dim_;
    const MetaValue* ascale = find("attention.scale");
    attn_scale_ = (ascale && ascale->is_num() && ascale->num() > 0.0) ? (float) ascale->num()
                                                                      : (1.f / std::sqrt((float) head_dim_));

    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;

    need(n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention.head_count");
    need(head_dim_ > 0 && shape_i("attention.value_length") == head_dim_,
         "the attention's keys and values differ in length");
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_, "bad rope.dimension_count");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(s_dim_ > 0 && s_dim_ % 32 == 0 && s_dim_ <= 256, "ssm.state_size is not a multiple of 32 up to 256");
    need(k_heads_ > 0 && v_heads_ % k_heads_ == 0 && d_inner_ == v_heads_ * s_dim_, "bad ssm head counts");

    // IMRoPE dimension sections (identical to Qwen3.5)
    if (const MetaValue* sec = find("rope.dimension_sections")) {
        need(sec->type == MetaType::ARRAY && sec->items.size() >= 3, "bad rope.dimension_sections");
        int sections[4] = {}, covered = 0;
        for (size_t i = 0; i < 4 && i < sec->items.size(); ++i) covered += sections[i] = (int) sec->items[i].u;
        need(covered > 0, "empty rope.dimension_sections");
        for (int pair = 0; pair < n_rot_ / 2; ++pair) {
            const int s = pair % covered;
            need(s < 3 * sections[s % 3], "rope.dimension_sections assigns pairs to unused axis");
        }
        sections_ = covered;
    } else {
        sections_ = 1;
    }
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) n_rot_);

    // Layer recurrence & QSA compression ratios
    const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
    rec_layers_.assign((size_t) n_all, false);
    if (const MetaValue* rec = find("attention.recurrent_layers")) {
        need(rec->type == MetaType::ARRAY && (int) rec->items.size() >= n_layer_, "bad attention.recurrent_layers");
        for (int i = 0; i < n_all; ++i)
            rec_layers_[(size_t) i] = i < (int) rec->items.size() ? (rec->items[(size_t) i].u != 0) : false;
    } else {
        const MetaValue* interval = find("full_attention_interval");
        const int iv = interval && interval->u > 0 ? (int) interval->u : 4;
        for (int i = 0; i < n_layer_; ++i) rec_layers_[(size_t) i] = ((i + 1) % iv) != 0;
    }

    const MetaValue* ih = find("attention.indexer.head_count");
    const MetaValue* id = find("attention.indexer.key_length");
    const MetaValue* itk = find("attention.indexer.top_k");
    idx_heads_ = ih ? (int) ih->u : 0;
    idx_dim_ = id ? (int) id->u : 0;
    idx_top_k_ = itk ? (int) itk->u : 0;

    compress_ratios_.assign((size_t) n_all, 0);
    int max_ratio = 0;
    if (const MetaValue* cr = find("attention.compress_ratios")) {
        need(cr->type == MetaType::ARRAY && (int) cr->items.size() >= n_layer_, "bad attention.compress_ratios");
        for (int i = 0; i < n_all; ++i) {
            const int r = i < (int) cr->items.size() ? (int) cr->items[(size_t) i].u : 0;
            compress_ratios_[(size_t) i] = r;
            if (r > max_ratio) max_ratio = r;
        }
    }
    if (max_ratio > 0) {
        need(idx_heads_ > 0 && idx_dim_ > 0 && idx_dim_ % 32 == 0 && idx_dim_ <= 256, "bad indexer geometry");
        need(idx_top_k_ > 0 && idx_top_k_ % max_ratio == 0, "bad indexer.top_k");
        need(max_ratio < kIdxRawRing, "compress_ratio exceeds indexer ring size");
        qsa_sel_cap_ = idx_top_k_ + max_ratio - 1;
    }

    // Optional PLE (Per-Layer Embedding) n-gram engram
    has_ple_ = false;
    ple_layer_ = -1;
    ple_direct_ = false;
    ple_table_ = nullptr;
    ple_gg_.reset();
    ple_gg_bytes_ = 0;
    gg_shadowed_ple_bytes_ = 0;
    if (const MetaValue* pl = find("ple.layers"); pl && pl->type == MetaType::ARRAY && !pl->items.empty()) {
        need(pl->items.size() == 1, "only single-layer PLE is supported");
        ple_layer_ = (int) pl->items[0].u;
        need(ple_layer_ >= 0 && ple_layer_ < n_layer_, "bad ple.layers index");
        ple_ngram_ = shape_i("ple.ngram_size");
        ple_per_gram_ = shape_i("ple.heads_per_ngram");
        ple_conv_k_ = shape_i("ple.conv_kernel");
        ple_head_dim_ = shape_i("embedding_length_per_layer_input");
        ple_n_heads_ = (ple_ngram_ - 1) * ple_per_gram_;
        ple_dim_ = ple_n_heads_ * ple_head_dim_;
        ple_dil_ = ple_ngram_;
        ple_hist_len_ = (ple_conv_k_ - 1) * ple_dil_;
        need(ple_ngram_ >= 2 && ple_ngram_ <= 8 && ple_per_gram_ >= 1 && ple_conv_k_ >= 1, "bad ple config");
        need(ple_dim_ == n_embd_, "ple_n_heads * ple_head_dim must equal embedding_length");

        ple_eos_ = shape_i("ple.eos_token_id");
        const MetaValue* img = find("ple.image_token_id");
        ple_img_ = (img && img->u != 0) ? (int32_t) img->u : ple_eos_;

        const MetaValue* mult = find("ple.layer_multipliers");
        const MetaValue* offs = find("ple.head_offsets");
        const MetaValue* vocs = find("ple.head_vocab_sizes");
        need(mult && mult->type == MetaType::ARRAY && (int) mult->items.size() == ple_ngram_,
             "bad ple.layer_multipliers");
        need(offs && offs->type == MetaType::ARRAY && (int) offs->items.size() == ple_n_heads_,
             "bad ple.head_offsets");
        need(vocs && vocs->type == MetaType::ARRAY && (int) vocs->items.size() == ple_n_heads_,
             "bad ple.head_vocab_sizes");
        ple_mult_.resize((size_t) ple_ngram_);
        for (int i = 0; i < ple_ngram_; ++i) ple_mult_[(size_t) i] = mult->items[(size_t) i].u;
        ple_offsets_.resize((size_t) ple_n_heads_);
        ple_vocab_sizes_.resize((size_t) ple_n_heads_);
        for (int i = 0; i < ple_n_heads_; ++i) {
            ple_offsets_[(size_t) i] = offs->items[(size_t) i].u;
            ple_vocab_sizes_[(size_t) i] = vocs->items[(size_t) i].u;
            need(ple_vocab_sizes_[(size_t) i] > 0, "zero ple.head_vocab_sizes entry");
        }

        // The 11+ GB PLE table never goes to VRAM; it is mapped on host.  With --ple-direct (opt-in) its rows come
        // straight off the disk through the same Direct n-gram row reader the Flash Next engine uses for its own
        // PLE: unbuffered reads, a ~100 MB row cache, a keep-alive for the SSD - a few tens of MB of host RAM for a
        // 150M-row table instead of paging a full map.  A reader that cannot open the file falls back to the map.
        // With --ple-gguf PATH (opt-in), per_layer_token_embd.weight is taken from that GGUF instead of gg_.
        const TensorInfo* pt = nullptr;
        const uint8_t* table_bytes = nullptr;
        size_t payload = 0;
        if (!opt_.ple_gguf.empty()) {
            ple_gg_ = std::make_unique<strata::GgufFile>(opt_.ple_gguf);
            ple_gg_bytes_ = (size_t) ple_gg_->file_size();
            pt = ple_gg_->find("per_layer_token_embd.weight");
            need(pt != nullptr && pt->shape.size() == 2 && (int) pt->shape[0] == ple_head_dim_,
                 "missing or bad per_layer_token_embd.weight in --ple-gguf");
            table_bytes = ple_gg_->tensor_data(*pt);
            payload = Shards::tensor_payload(*ple_gg_, *pt);
            if (const TensorInfo* shadowed = gg_->find("per_layer_token_embd.weight"))
                gg_shadowed_ple_bytes_ = gg_->payload(*shadowed);
        } else {
            pt = gg_->find("per_layer_token_embd.weight");
            need(pt != nullptr && pt->shape.size() == 2 && (int) pt->shape[0] == ple_head_dim_,
                 "missing or bad per_layer_token_embd.weight");
            table_bytes = gg_->data(*pt);
            payload = gg_->payload(*pt);
        }
        ple_type_ = pt->type;
        ple_table_rows_ = pt->shape[1];
        need(ple_table_rows_ > 0 && payload % ple_table_rows_ == 0, "bad per_layer_token_embd payload");
        ple_row_bytes_ = payload / (size_t) ple_table_rows_;
        ple_table_bytes_ = payload;
        need(ple_type_ == kTypeF32 || type_converts(ple_type_), "unsupported per_layer_token_embd type");
        if (ple_type_ != kTypeF32 && ple_type_ != kTypeF16 && ple_type_ != kTypeBF16) {
            const int bv = type_block_values(ple_type_);
            need(bv > 0 && ple_head_dim_ % bv == 0, "ple_head_dim not divisible by block size");
        }
        for (int i = 0; i < ple_n_heads_; ++i)
            need(ple_offsets_[(size_t) i] + ple_vocab_sizes_[(size_t) i] <= ple_table_rows_,
                 "ple head offset + vocab_size exceeds per_layer_token_embd rows");
#if !defined(STRATA_GPU_METAL)
        // Metal keeps the map: its unified-memory path writes small gathers into ple_emb_'s host view with no
        // copy at all, and there the map costs nothing extra.  Everywhere else the reader's own reads replace it.
        if (opt_.ple_direct) {
            std::string ple_path;
            uint64_t ple_off = 0;
            bool have_loc = false;
            if (ple_gg_) {
                ple_path = ple_gg_->path();
                ple_off = ple_gg_->data_start() + pt->offset;
                have_loc = true;
            } else {
                const auto [file, off] = gg_->place(table_bytes);
                if (file >= 0) {
                    ple_path = gg_->paths()[(size_t) file];
                    ple_off = off;
                    have_loc = true;
                }
            }
            if (have_loc) {
                ple_reader_ = std::make_unique<strata::ngram::PleReader>();
                std::string err;
                if (ple_reader_->open(ple_path, ple_off, ple_table_rows_, 256, 1u << 20, err, true,
                                      (uint32_t) ple_row_bytes_)) {
                    ple_reader_->set_keepalive(100.0, 60.0);   // the Flash Next serve's own defaults
                    ple_direct_ = true;
                    const char* ahead = std::getenv("STRATA_QWEN4_PLE_AHEAD");
#ifdef _WIN32
                    // Windows: off unless asked (#508: an RX 5700 XT with a QLC NVMe read a 6,000-token prompt no faster
                    // with it, and its chunks made 15% more SSD reads)
                    ple_ahead_ = ahead && ahead[0] == '1';
#else
                    ple_ahead_ = !(ahead && ahead[0] == '0');
#endif
                    if (ple_ahead_)
                        ple_ahead_raw_.resize((size_t) kPleAhead * (size_t) ple_n_heads_ * ple_row_bytes_);
                } else {
                    std::fprintf(stderr, "strata-poly: qwen4: the direct PLE table reader would not open (%s); "
                                         "mapping the table instead\n",
                                 err.c_str());
                    ple_reader_.reset();
                }
            }
        }
#endif
        if (!ple_direct_) ple_table_ = table_bytes;
        if (ple_gg_) {
            std::fprintf(stderr, "strata-poly: qwen4: PLE table from %s (%s, %llu rows, %.2f GiB, %s)\n",
                         ple_gg_->path().c_str(), pt->type_name(), (unsigned long long) ple_table_rows_,
                         (double) ple_table_bytes_ / 1073741824.0, ple_direct_ ? "direct" : "mmap");
        }
        has_ple_ = true;
    } else if (!opt_.ple_gguf.empty()) {
        throw std::runtime_error("--ple-gguf: this model has no PLE n-gram table");
    }

    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    lane_slots_ = true;
    swiglu_q8_ = true;

    // Opt-in Looped Qwen4 sidecar (--loop-adapter)
    loop_host_.reset();
    loop_dev_ = {};
    loop_core_start_ = loop_core_end_ = 0;
    loop_n_pass_ = 1;
    loop_entry_rank_ = loop_mixer_rank_ = 0;
    loop_mixer_core_exit_ = true;
    loop_s_hat_mul_ref_rms_ = false;
    loop_delta_rms_match_ = false;
    loop_cd_omega_ = 0.f;
    loop_cd_ref_first_ = true;
    loop_cd_per_stream_ = true;
    loop_mixer_slot_.assign((size_t) n_layer_, -1);
    pass_ = 0;

    if (!opt_.loop_adapter.empty()) {
        auto host = std::make_unique<Qwen4LoopHostWeights>(load_qwen4_loop_adapter(opt_.loop_adapter, opt_.loop_passes));
        const Qwen4LoopConfig& lc = host->cfg;
        need(lc.hc_count == hc_, "loop adapter hc_count does not match model hyper_connection.count");
        need(lc.hidden_size == n_embd_, "loop adapter hidden_size does not match model embedding_length");
        need(lc.core_start > 0 && lc.core_start < lc.core_end && lc.core_end <= n_layer_,
             "loop adapter core range outside model layers");
        if (has_ple_) {
            need(ple_layer_ < lc.core_start, "loop adapter core_start must be after PLE layer");
        }
        loop_core_start_ = lc.core_start;
        loop_core_end_ = lc.core_end;
        loop_n_pass_ = lc.num_passes;
        loop_entry_rank_ = lc.entry_rank;
        loop_mixer_rank_ = lc.mixer_rank;
        loop_mixer_core_exit_ = lc.mixer_core_exit;
        loop_s_hat_mul_ref_rms_ = lc.s_hat_mul_ref_rms;
        loop_delta_rms_match_ = lc.delta_rms_match;
        loop_cd_omega_ = opt_.loopcd_set ? opt_.loopcd_hidden : lc.loop_cd_omega;
        loop_cd_ref_first_ = opt_.loopcd_ref.empty() ? lc.loop_cd_ref_first : (opt_.loopcd_ref == "first");
        loop_cd_per_stream_ = lc.loop_cd_per_stream;
        if (loop_cd_omega_ != 0.f && loop_n_pass_ < 2) {
            throw std::runtime_error("--loopcd-hidden requires at least 2 loop passes");
        }
        if (loop_on()) {
            const bool owns_core = (lo_ <= loop_core_start_ && hi_ >= loop_core_end_);
            const bool disjoint_core = (hi_ <= loop_core_start_ || lo_ >= loop_core_end_);
            need(owns_core || disjoint_core, "layer-split cannot split inside looped core");
            for (size_t mi = 0; mi < lc.mixer_layers.size(); ++mi) {
                loop_mixer_slot_[(size_t) lc.mixer_layers[mi]] = (int) mi;
            }
            // Ensure Engine::wf_ is large enough to unpack BF16 entry_a [entry_rank, 2*hc_dim] during prompt prefill.
            const size_t entry_a_elems = (size_t) loop_entry_rank_ * (size_t) (2 * hc_dim_);
            const size_t entry_b_elems = (size_t) hc_dim_ * (size_t) std::max(loop_entry_rank_, loop_mixer_rank_);
            bf16_max_ = std::max({bf16_max_, entry_a_elems, entry_b_elems});
            loop_host_ = std::move(host);
        }
        if (!split_ || (lo_ <= loop_core_start_ && hi_ >= loop_core_end_)) {
            std::fprintf(stderr,
                         "strata-poly: Looped Qwen4 adapter loaded: core=L%d..L%d, T=%d, mixers=%zu (%s), "
                         "s_hat=%s, delta_rms_match=%s, loopcd_omega=%.3f (%s, %s)\n",
                         loop_core_start_, loop_core_end_ - 1, loop_n_pass_, lc.mixer_layers.size(),
                         loop_mixer_core_exit_ ? "core_exit" : "layer_tap",
                         loop_s_hat_mul_ref_rms_ ? "mul_ref_rms" : "rms_match",
                         loop_delta_rms_match_ ? "true" : "false", loop_cd_omega_,
                         loop_cd_ref_first_ ? "first" : "prev",
                         loop_cd_per_stream_ ? "per_stream" : "global");
        }
    }
    validate_draft_head_options();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // In a prompt's read of several calls, a call's row tables go to the card by a kernel, not behind the experts'
    // copies, as Inkling 2's (kernel_tables_): the same tables reach the same buffers.  STRATA_QWEN4_KERNEL_TABLES=0
    // turns it off.
    {
        const char* v = std::getenv("STRATA_QWEN4_KERNEL_TABLES");
        kernel_tables_ = !(v && v[0] == '0');
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // Enable B6=2 (bitwise-exact 2-row-per-block multi-column MMVQ for Q4_K/Q5_K/Q6_K/IQ4_XS) on CUDA unless the user
    // explicitly set STRATA_B6_MMVQ_ROWS; measured +4-5% on Qwen4 DFlash2 with 0 extra VRAM.
    const char* b6_env = std::getenv("STRATA_B6_MMVQ_ROWS");
    if ((!b6_env || !*b6_env) && prev_b6_rows_ < 0) {
        prev_b6_rows_ = kernels::native_mmvq_b6_rows();
        kernels::native_mmvq_set_b6_rows(2);
    }
#endif
}

Dev Qwen4::load_hc_norm(const TensorInfo* t, const std::string& name) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    if (t->shape.size() == 2) return upload(t, name, n_embd_, hc_, kF32);
    return upload(t, name, hc_dim_, 1, kF32);
}

Qwen4::GrWeights Qwen4::load_gr(int il, const char* prefix, bool need_inject) {
    auto tname = [&](const char* suf) { return std::string(prefix) + suf; };
    auto get_t = [&](const char* suf) -> const TensorInfo* {
        const std::string s = tname(suf);
        return il >= 0 ? tensor(il, s.c_str()) : gg_->find(s);
    };
    auto full_name = [&](const char* suf) {
        const std::string s = tname(suf);
        return il >= 0 ? blk(il, s.c_str()) : s;
    };
    GrWeights w{};
    w.norm = load_hc_norm(get_t("_norm.weight"), full_name("_norm.weight"));
    if (need_inject && get_t("_down_inject.weight")) {
        w.down_inject = upload(get_t("_down_inject.weight"), full_name("_down_inject.weight"),
                               hc_dim_, hc_lr_ + hc_, kAnyMat);
    } else {
        w.down = upload(get_t("_down.weight"), full_name("_down.weight"), hc_dim_, hc_lr_, kAnyMat);
        if (need_inject)
            w.inject = upload(get_t("_inject.weight"), full_name("_inject.weight"), hc_dim_, hc_, kAnyMat);
    }
    w.up = upload(get_t("_up.weight"), full_name("_up.weight"), hc_lr_, hc_dim_, kAnyMat);
    return w;
}

void Qwen4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    B.hc_attn = load_gr(il, "hc_attn", true);
    B.hc_ffn = load_gr(il, "hc_ffn", true);
    B.gdn = rec_layers_[(size_t) il];
    B.has_ple = has_ple_ && il == ple_layer_;
    B.idx_block = B.gdn ? 0 : compress_ratios_[(size_t) il];

    L.fixed = B.gdn || kv_ring() == 0;

    if (B.has_ple) {
        B.ple_key = mat("ple_key.weight", ple_dim_, hc_dim_);
        B.ple_value = mat("ple_value.weight", ple_dim_, n_embd_);
        B.ple_norm_key = load_hc_norm(tensor(il, "ple_norm_key.weight"), blk(il, "ple_norm_key.weight"));
        B.ple_norm_query = load_hc_norm(tensor(il, "ple_norm_query.weight"), blk(il, "ple_norm_query.weight"));
        B.ple_norm_conv = load_hc_norm(tensor(il, "ple_norm_conv.weight"), blk(il, "ple_norm_conv.weight"));
        B.ple_conv1d = f32("ple_conv1d.weight", ple_conv_k_, hc_dim_);
        ple_extra_off_ = extra_bytes_;
        extra_bytes_ += (size_t) (ple_ngram_ - 1) * sizeof(int32_t);
    }

    if (B.gdn) {
        if (tensor(il, "attn_qkv_gate.weight")) {
            B.wqkv_gate = mat("attn_qkv_gate.weight", n_embd_, conv_dim_ + d_inner_);
        } else {
            B.wqkv = mat("attn_qkv.weight", n_embd_, conv_dim_);
            B.wz = mat("attn_gate.weight", n_embd_, d_inner_);
        }
        if (tensor(il, "ssm_beta_alpha.weight")) {
            B.beta_alpha = mat("ssm_beta_alpha.weight", n_embd_, 2 * v_heads_);
        } else {
            B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
            B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
        }
        B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.a = f32("ssm_a", v_heads_);
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        B.wo = mat("ssm_out.weight", d_inner_, n_embd_);
        ++n_gdn_;
        n_gdn_slots_ += (loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? loop_n_pass_ : 1;
    } else {
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        const int passes = (loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? loop_n_pass_ : 1;
        if (B.idx_block > 0 && !basinkv_on()) {
            B.idx_q_proj = mat("indexer.q_proj.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
            B.idx_k_proj = mat("indexer.k_proj.weight", n_embd_, idx_dim_);
            B.idx_q_norm = f32("indexer.q_norm.weight", idx_dim_);
            B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
            for (int p = 0; p < passes; ++p) {
                slots_[(size_t) slot_of(il, p)].extra_off = extra_bytes_;
                extra_bytes_ += (size_t) (B.idx_block - 1) * (size_t) idx_dim_ * sizeof(float);
            }
            ++n_qsa_;
            n_qsa_slots_ += passes;
        }
        ++n_attn_;
        n_attn_slots_ += passes;
    }

    load_moe(il);
#if defined(STRATA_GPU_METAL)
    // Metal's q4_shexp_gate_mul reads sh_gate_inp directly as FP32.
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
#else
    B.sh_gate_inp = upload(tensor(il, "ffn_gate_inp_shexp.weight"), blk(il, "ffn_gate_inp_shexp.weight"),
                           n_embd_, 1, kExactBF16);
#endif

    if (il == n_layer_ - 1) {
        out_hc_ = load_gr(-1, "output_hc", false);
    }
}

void Qwen4::validate_draft_head_options() {
    draft_vocab_file_.clear();
    draft_vocab_ids_.clear();
    draft_head_q4_ = false;

    const char* env_vf = std::getenv("STRATA_QWEN4_DRAFT_VOCAB_FILE");
    draft_vocab_file_ = !opt_.draft_vocab_file.empty() ? opt_.draft_vocab_file : (env_vf && *env_vf ? env_vf : "");

    bool env_q4_on = false;
    if (const char* env_q4 = std::getenv("STRATA_QWEN4_DRAFT_HEAD_Q4"); env_q4 && *env_q4) {
        if (std::strcmp(env_q4, "1") == 0) env_q4_on = true;
        else if (std::strcmp(env_q4, "0") == 0) env_q4_on = false;
        else throw std::runtime_error(std::string("qwen4: STRATA_QWEN4_DRAFT_HEAD_Q4=") + env_q4 + " (expected 0 or 1)");
    }
    draft_head_q4_ = opt_.draft_head_q4 || env_q4_on;

    bool h2_on = false;
#if !defined(STRATA_GPU_METAL)
    if (const char* env_h2 = std::getenv("STRATA_QWEN4_DRAFT_HEAD2"); env_h2 && env_h2[0] == '1') h2_on = true;
#endif
    const char* env_dv = std::getenv("STRATA_POLY_DF2_VOCAB");
    const bool df2_vocab_env_on = (env_dv && *env_dv);

    if (!draft_vocab_file_.empty() && opt_.draft_vocab >= 0)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with --draft-vocab");
    if (!draft_vocab_file_.empty() && df2_vocab_env_on)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with STRATA_POLY_DF2_VOCAB");
    if (draft_head_q4_ && h2_on)
        throw std::runtime_error(
            "qwen4: --draft-head-q4 / STRATA_QWEN4_DRAFT_HEAD_Q4=1 cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1");
    if (!draft_vocab_file_.empty() && h2_on)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1");
    if ((!draft_vocab_file_.empty() || draft_head_q4_) && opt_.batch > 0 && opt_.batch_mtp)
        throw std::runtime_error("qwen4: --draft-vocab-file and --draft-head-q4 cannot be combined with --batch-mtp");

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    if (draft_head_q4_)
        throw std::runtime_error("qwen4: --draft-head-q4 / STRATA_QWEN4_DRAFT_HEAD_Q4=1 is supported on CUDA and HIP only");
    if (!draft_vocab_file_.empty() && (opt_.draft_model.empty() || dg_ != nullptr))
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE with MTP is supported on CUDA and HIP only "
            "(use --dflash2 on Metal)");
#endif

    if (!draft_vocab_file_.empty()) {
        std::string err;
        if (!load_draft_vocab_file(draft_vocab_file_, n_vocab_, draft_vocab_ids_, err))
            throw std::runtime_error("qwen4: " + err);
    }
}

void Qwen4::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = load_hc_norm(tensor(n_layer_, "nextn.hnorm.weight"), blk(n_layer_, "nextn.hnorm.weight"));
    d_hc_head_ = load_gr(n_layer_, "nextn.hc_head", false);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Pass 1 only (output_.p is populated after dense_ allocation). Only build an MTP draft head when the embedded
    // or standalone-GGUF MTP block is active (not when --no-draft, --window 1, or DFlash2 is active).
    const bool mtp_active = opt_.draft && opt_.window != 1 && (opt_.draft_model.empty() || dg_ != nullptr);
    if (mtp_active && output_.p && (draft_head_q4_ || !draft_vocab_ids_.empty())) {
        const int64_t n_rows = !draft_vocab_ids_.empty() ? (int64_t) draft_vocab_ids_.size()
                                                         : (int64_t) Engine::draft_rows();
        const size_t orig_row_bytes =
            (output_.type == kTypeF32)                              ? ((size_t) n_embd_ * 4u)
            : (output_.type == kTypeF16 || output_.type == kTypeBF16) ? ((size_t) n_embd_ * 2u)
                                                                    : kernels::native_mmvq_weight_bytes((int) output_.type, n_embd_, 1);
        if (!draft_vocab_ids_.empty()) {
            const size_t dv_bytes = draft_vocab_ids_.size() * sizeof(int32_t);
            mtp_dvocab_ = (int32_t*) dmalloc(dv_bytes, "MTP curated draft vocab");
            h2d(mtp_dvocab_, draft_vocab_ids_.data(), dv_bytes);
        }
        if (draft_head_q4_) {
            if (!q4_draft_head_type_supported(output_.type))
                throw std::runtime_error("qwen4: --draft-head-q4 does not support output.weight GGUF type " +
                                         std::to_string(output_.type));
            const int align = q4_draft_head_type_align(output_.type);
            if ((n_embd_ % align) != 0)
                throw std::runtime_error("qwen4: --draft-head-q4 requires n_embd divisible by " +
                                         std::to_string(align));
            const size_t q4_bytes = q4_draft_head_bytes(n_embd_, n_rows);
            mtp_head_q4_ = dmalloc(q4_bytes, "MTP Q4_0 draft head");
            mtp_head_q4_act_ = dmalloc(q4_draft_head_act_bytes(n_embd_, 1), "MTP Q4_0 draft head scratch");
            q4_draft_head_pack(output_.p, output_.type, n_embd_, n_vocab_, mtp_dvocab_, n_rows, mtp_head_q4_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "MTP Q4_0 draft head pack");
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: qwen4: MTP Q4_0 draft head (%d/%d rows%s, %.1f MiB vs %.1f MiB native; "
                         "target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, mtp_dvocab_ ? ", curated vocab" : "",
                         (double) q4_bytes / 1048576.0, (double) ((size_t) n_rows * orig_row_bytes) / 1048576.0);
        } else {
            if (output_.type != kTypeF32 && output_.type != kTypeBF16 &&
                !kernels::native_mmvq_supported((int) output_.type))
                throw std::runtime_error("qwen4: --draft-vocab-file unsupported output.weight GGUF type " +
                                         std::to_string(output_.type));
            const size_t sub_bytes = (size_t) n_rows * orig_row_bytes;
            mtp_head_sub_ = dmalloc(sub_bytes, "MTP curated draft head");
            q4_draft_head_gather_rows(output_.p, (int64_t) orig_row_bytes, mtp_dvocab_, n_rows, mtp_head_sub_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "MTP curated draft head gather");
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: qwen4: MTP curated draft head (%d/%d rows, %.1f MiB; target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, (double) sub_bytes / 1048576.0);
        }
        return;
    }
#endif
#if !defined(STRATA_GPU_METAL)
    // STRATA_QWEN4_DRAFT_HEAD2=1 (opt-in): the block's guesses from a 2-bit copy of the whole output matrix
    // (pick_guess()), every token of the vocabulary where the head's own product takes the first 131,072
    // (guess_vocab()), in less time: a guess outside them has no chance, and in French, Dutch or Russian prose 13 to 66%
    // of the tokens are.  It costs 152 MiB of VRAM, which English text, nearly all below 131,072, gets nothing for.
    const char* h2 = std::getenv("STRATA_QWEN4_DRAFT_HEAD2");
    // (not with --no-draft, --window 1 or a DFlash2 drafter: the block does not guess then)
    if (h2 && h2[0] == '1' && opt_.draft && opt_.window != 1 && opt_.draft_model.empty() && output_.p &&
        output_.type == 14u /* Q6_K */ && output_.n_in == 2048) {
        head2_rows_ = opt_.draft_vocab > 0 ? std::min(opt_.draft_vocab, n_vocab_) : n_vocab_;
        head2_ = dmalloc(q4_head2_bytes(head2_rows_), "the draft head's 2-bit copy");
        head2_scratch_ = dmalloc(q4_head2_scratch_bytes(head2_rows_), "scratch");
        q4_head2_pack(output_.p, output_.n_in, head2_rows_, head2_, st_);
        ck(cudaStreamSynchronize(cs(st_)), "the draft head's 2-bit copy");
        std::fprintf(stderr,
                     "strata-poly: qwen4: the draft block's guesses from a 2-bit copy of the output matrix (%d rows, "
                     "%.0f MiB)\n",
                     head2_rows_, q4_head2_bytes(head2_rows_) / 1048576.0);
    }
#endif
}

#if !defined(STRATA_GPU_METAL)
bool Qwen4::pick_guess(Likeliest* out) {
    if (head2_) {
        q4_head2_pick(head2_, output_.p, xn_, head2_rows_, head2_scratch_, out, st_);
        return true;
    }
#if !defined(STRATA_GPU_SYCL)
    if (mtp_dvocab_) {
        q4_likeliest_remap(logits_, mtp_head_rows_, mtp_dvocab_, out, st_);
        return true;
    }
#endif
    return false;
}
#endif

void Qwen4::load_block_drafter() {
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    if (split_ || opt_.batch > 0) {
        std::fprintf(stderr, "strata-poly: DFlash2 drafter disabled (%s)\n",
                     split_ ? "--layer-split is active" : "--batch > 0 is active");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.quant = DFlash2Drafter::WeightQuant::kAuto;
    opts.head_q4 = draft_head_q4_;
    if (const char* cb = std::getenv("STRATA_POLY_DF2_CB_Q4"); cb && cb[0] == '1') opts.codebook_q4 = true;

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts))
        throw std::runtime_error("failed to load DFlash2 drafter (" + opt_.draft_model + "): " + err);

    const uint8_t* te = tok_embd_;
    const uint32_t tt = tok_type_;
    const size_t trow = tok_row_;
    const int ne = n_embd_;
    const int nv = n_vocab_;
    if (!d->bind_host_embed(
            [te, tt, trow, ne, nv](int32_t tok, float* out) {
                if (tok < 0 || tok >= nv) {
                    std::memset(out, 0, (size_t) ne * sizeof(float));
                    return;
                }
                const uint8_t* src = te + (size_t) tok * trow;
                if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
                else type_to_floats(tt, src, out, ne);
            },
            err))
        throw std::runtime_error("failed to bind DFlash2 embeddings: " + err);

    int64_t bind_rows = n_vocab_;
    int64_t active_rows = n_vocab_;
    if (!draft_vocab_ids_.empty()) {
        bind_rows = n_vocab_;
        active_rows = (int64_t) draft_vocab_ids_.size();
    } else if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < n_vocab_) bind_rows = active_rows = v;
    } else if (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) {
        bind_rows = active_rows = opt_.draft_vocab;
    } else if (opt_.draft_vocab < 0) {
        bind_rows = active_rows = Engine::draft_rows();
    }
    // Without draft_vocab_ids_ or draft_head_q4_, slices output_.p in-place (zero extra head VRAM).
    // With draft_vocab_ids_ and/or draft_head_q4_, gathers/packs selected rows into a separate draft head while
    // leaving target output_.p 100% untouched.
    if (!d->bind_head(output_.p, output_.type, bind_rows, draft_vocab_ids_, err, output_.scale))
        throw std::runtime_error("failed to bind DFlash2 LM head: " + err);

    opt_.window = std::min(opt_.window, d->block_size());
    const int max_d = std::max(1, std::min(d->block_size() - 1, opt_.window - 1));
    d->set_max_drafts(max_d);
    if (!d->prepare(d->landing(), err))
        throw std::runtime_error("failed to prepare DFlash2 graphs: " + err);

    df2_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int il = taps[(size_t) s];
        if (il >= 0 && il < n_layer_) df2_tap_slot_[(size_t) il] = s;
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
    h_df2_ring_ = (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "DFlash2 prompt tap ring");
    d_df2_stage_ = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float), "DFlash2 prompt tap stage");
    d_df2_backup_ =
        (float*) dmalloc((size_t) DFlash2Drafter::kMaxRows * tap_floats * sizeof(float), "DFlash2 landing backup");
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_df2_tap");
    ev_df2_tap_ = ev;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_row_off_ = 0;
    df2_in_replay_ = false;
    df2_ring_dirty_ = false;

    std::fprintf(stderr,
                 "strata-poly: DFlash2 drafter loaded (%s, %d layers, block=%d, taps=%d, head=%s, "
                 "head_vocab=%lld/%d%s, causal=%d, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_quant_name(), d->config().num_layers, d->block_size(), d->n_taps(),
                 draft_head_q4_ ? "q4_0" : "native", (long long) active_rows, n_vocab_,
                 !draft_vocab_ids_.empty() ? " (file)" : "", d->is_causal() ? 1 : 0,
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    df2_ = std::move(d);
#if !defined(STRATA_GPU_METAL)
    if (opt_.window > kSnapPlaces + 1) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t extra = (size_t) (opt_.window - 1 - kSnapPlaces) * recurrent_floats() * sizeof(float);
            if (free_b > extra + (size_t(1536) << 20)) full_snaps_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
}

size_t Qwen4::recurrent_floats() const {
    size_t n = size_t(n_gdn_slots_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
    if (has_ple_ && runs(ple_layer_)) n += size_t(ple_hist_len_) * (size_t) hc_dim_;
    return n;
}

size_t Qwen4::extra_bytes() const { return extra_bytes_; }

int Qwen4::widest() const {
    int w = std::max({hc_dim_, d_inner_, n_head_ * head_dim_, 2 * n_embd_});
    if (loop_on()) w = std::max(w, 2 * hc_dim_);
    return w;
}

void Qwen4::upload_loop_adapter() {
    if (!loop_host_ || !loop_on()) return;
    const Qwen4LoopHostWeights& H = *loop_host_;
    auto up_f32 = [&](const std::vector<float>& v, int n_in, int n_out) -> Dev {
        void* p = dmalloc(v.size() * sizeof(float), "loop adapter f32");
        h2d(p, v.data(), v.size() * sizeof(float));
        return Dev{p, kTypeF32, n_in, n_out, 1.0f};
    };
    auto up_bf16 = [&](const std::vector<uint16_t>& v, int n_in, int n_out) -> Dev {
        void* p = dmalloc(v.size() * sizeof(uint16_t), "loop adapter bf16");
        h2d(p, v.data(), v.size() * sizeof(uint16_t));
        return Dev{p, kTypeBF16, n_in, n_out, 1.0f};
    };

    loop_dev_.entry_norm_s = up_f32(H.entry_norm_s, hc_dim_, 1);
    loop_dev_.entry_norm_a = up_f32(H.entry_norm_a, hc_dim_, 1);
    loop_dev_.entry_a = up_bf16(H.entry_a_bf16, 2 * hc_dim_, loop_entry_rank_);
    loop_dev_.entry_b = up_bf16(H.entry_b_bf16, loop_entry_rank_, hc_dim_);

    loop_dev_.mixers.resize(H.mixers.size());
    for (size_t mi = 0; mi < H.mixers.size(); ++mi) {
        loop_dev_.mixers[mi].layer_id = H.mixers[mi].layer_id;
        loop_dev_.mixers[mi].norm = up_f32(H.mixers[mi].norm, hc_dim_, 1);
        loop_dev_.mixers[mi].mix_a = up_bf16(H.mixers[mi].mix_a_bf16, hc_dim_, loop_mixer_rank_);
        loop_dev_.mixers[mi].mix_b = up_bf16(H.mixers[mi].mix_b_bf16, loop_mixer_rank_, hc_dim_);
    }

    loop_dev_.passes.resize(H.passes.size());
    for (size_t pi = 0; pi < H.passes.size(); ++pi) {
        loop_dev_.passes[pi].gs_tanh = up_f32(H.passes[pi].gs_tanh, hc_dim_, 1);
        loop_dev_.passes[pi].gm_eff = up_f32(H.passes[pi].gm_eff, hc_dim_, 1);
        loop_dev_.passes[pi].mixer_gates.resize(H.passes[pi].mixer_gates.size());
        for (size_t mi = 0; mi < H.passes[pi].mixer_gates.size(); ++mi) {
            loop_dev_.passes[pi].mixer_gates[mi].gamma_eff = up_f32(H.passes[pi].mixer_gates[mi].gamma_eff, hc_dim_, 1);
            loop_dev_.passes[pi].mixer_gates[mi].one_plus_dkappa_eff =
                up_f32(H.passes[pi].mixer_gates[mi].one_plus_dkappa_eff, hc_dim_, 1);
        }
    }
    ck(cudaStreamSynchronize(cs(st_)), "upload loop adapter");
    loop_host_.reset();
}

void Qwen4::alloc_caches() {
    const int ring = kv_ring();
    if (ring > 0 && !axes_)
        std::fprintf(stderr, "strata-poly: Qwen4 KV resident: %d cells in VRAM, %d in pinned RAM\n",
                     ring, opt_.max_context);
    if (opt_.kv_format == KvFmt::kQ8_0 && !axes_) {
        const size_t row_bytes = (size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        std::fprintf(stderr, "strata-poly: Qwen4 q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
    if (opt_.kv_format == KvFmt::kQ4_0 && !axes_) {
        const size_t q4_row_bytes = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        std::fprintf(stderr, "strata-poly: Qwen4 q4_0 KV cache: %zu bytes a row (%zu K + %zu V)\n", 2 * q4_row_bytes,
                     q4_row_bytes, q4_row_bytes);
    }
    if (nvfp4_kv() && !axes_) {
        const size_t r = nvfp4_row_bytes();
        std::fprintf(stderr, "strata-poly: Qwen4 nvfp4 KV cache: %zu bytes a row (%zu K + %zu V)\n", 2 * r, r, r);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    const size_t width = (size_t) n_kv_ * head_dim_;
    const size_t codes_row = width;
    const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t nvfp4_row = nvfp4_kv() ? nvfp4_row_bytes() : 0;

    int8_t* codes = nullptr;
    uint16_t* scales = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (opt_.kv_format == KvFmt::kQ8_0 && ring == 0) {
        int attn_n = 0;
        for (const CacheSlot& S : slots_) attn_n += runs(S.il) && !blocks_[(size_t) S.il].gdn;
        kv_rs_ = size_t(attn_n) * 2 * width;
        if (kv_rs_) {
            codes = (int8_t*) kv_alloc(kv_rs_, 1);
            scales = (uint16_t*) kv_alloc(kv_rs_ / 32 * sizeof(uint16_t), 1);
        }
    }
#endif

    float* st = state_;
    int basin_idx = 0;
    for (size_t si = 0; si < slots_.size(); ++si) {
        CacheSlot& S = slots_[si];
        Block& B = blocks_[(size_t) S.il];
        if (!runs(S.il)) continue;
        if (S.pass == 0 && B.has_ple) {
            B.ple_hist = st;
            st += ple_n;
        }
        if (B.gdn) {
            S.past = st;
            st += past_n;
            S.s = st;
            st += s_n;
        } else if (basinkv_on()) {
            S.basin_layer = basin_idx++;
        } else {
            if (codes) {
                S.k_codes = codes;
                S.v_codes = codes + width;
                S.k_scales = scales;
                S.v_scales = scales + width / 32;
                codes += 2 * width;
                scales += 2 * width / 32;
            } else if (nvfp4_kv()) {
                S.k_nvfp4 = (uint8_t*) kv_alloc(nvfp4_row, 1);
                S.v_nvfp4 = (uint8_t*) kv_alloc(nvfp4_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_k_nvfp4 = (uint8_t*) hmalloc(full * nvfp4_row, "pinned RAM attention k_nvfp4");
                    S.h_v_nvfp4 = (uint8_t*) hmalloc(full * nvfp4_row, "pinned RAM attention v_nvfp4");
                }
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                if (ring == 0) {
                    S.k_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                    S.v_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                }
                S.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                S.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_k_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention k_q4");
                    S.h_v_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention v_q4");
                }
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                S.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                S.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_k_codes = (int8_t*) hmalloc(full * codes_row, "pinned RAM attention k_codes");
                    S.h_k_scales = (uint16_t*) hmalloc(full * scales_row, "pinned RAM attention k_scales");
                    S.h_v_codes = (int8_t*) hmalloc(full * codes_row, "pinned RAM attention v_codes");
                    S.h_v_scales = (uint16_t*) hmalloc(full * scales_row, "pinned RAM attention v_scales");
                }
            } else {
                S.keys = (uint16_t*) kv_alloc(row, 1);
                S.vals = (uint16_t*) kv_alloc(row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_keys = (uint16_t*) hmalloc(full * row, "pinned RAM attention keys");
                    S.h_vals = (uint16_t*) hmalloc(full * row, "pinned RAM attention vals");
                }
            }
            if (B.idx_block > 0) {
                S.idx_raw_ring = (float*) seq_alloc((size_t) kIdxRawRing * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer raw ring");
                if (ring > 0) {
                    // Under --kv-resident, kv_alloc() caps reservations to opt_.kv_resident rows, whereas QSA
                    // pools and scores every block across the full opt_.max_context (512 B per 4-token block).
                    const size_t n_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                    S.idx_pool = (float*) seq_alloc(n_blocks * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer pool (streamed KV)");
                } else {
                    S.idx_pool = (float*) kv_alloc((size_t) idx_dim_ * sizeof(float), B.idx_block);
                }
            }
        }
    }

    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), size_t(1), (size_t) rows_);
    if (axes_) return;

    if (basinkv_on() && basin_idx > 0) {
        BasinKvConfig cfg;
        cfg.n_layers     = basin_idx;
        cfg.n_head_q     = n_head_;
        cfg.n_head_kv    = n_kv_;
        cfg.head_dim     = head_dim_;
        cfg.rope_dim     = n_rot_;
        cfg.block_size   = 16;
        basinkv_partition_window(opt_.basinkv_resident, cfg.block_size,
                                 cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len  = opt_.max_context;
        cfg.transfer_cap = opt_.basinkv_cap;
        cfg.quest_alpha  = opt_.basinkv_alpha;
        cfg.sphere_beta  = opt_.basinkv_beta;
        cfg.index_mode   = basinkv_parse_index_mode(opt_.basinkv_index);
        cfg.host_quant   = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        cfg.device_id    = device_;
        basinkv_ = std::make_unique<BasinKvPool>();
        basinkv_->init(cfg);
        const BasinKvFootprint fp = basinkv_->footprint();
        const double mib = 1.0 / double(1024 * 1024);
        std::fprintf(stderr,
                     "strata-poly: Qwen4 BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                     "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, UVA=%s | "
                     "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                     cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                     cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                     cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                     basinkv_->is_using_uva() ? "on" : "off (staged fallback)",
                     fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                     fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
        basin_stage_rows_ = std::min(opt_.max_context, std::max(4096, rows_));
        basin_stage_k_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage K");
        basin_stage_v_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage V");
    }

    // Ensure score_ holds both dense attention scores and QSA split-K partial buffers (<= 16 rows).
    const size_t dense_sf = (size_t) chunk_ * (size_t) n_head_ * (size_t) opt_.max_context;
    const size_t qsa_chunks = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) ((qsa_sel_cap_ + 63) / 64) : 0;
    const size_t qsa_part_sf = qsa_chunks > 0 ? size_t(16) * (size_t) n_head_ * qsa_chunks * (size_t) (head_dim_ + 2) : 0;
    const size_t qsa_score_min = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) std::max(8, opt_.window) * (size_t) ((opt_.max_context + 3) / 4) : 0;
    score_floats_ = std::max({dense_sf, qsa_part_sf, qsa_score_min});
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    score_ = (float*) dmalloc(score_floats_ * sizeof(float), "the attention's scores");
#endif

    if (has_ple_ && runs(ple_layer_)) {
        ple_ring_.assign((size_t) (opt_.batch + 1), {});
        for (auto& rg : ple_ring_) rg.fill(ple_eos_);
        ple_idx_.resize((size_t) rows_ * (size_t) ple_n_heads_);
        h_ple_emb_ = (float*) hmalloc((size_t) rows_ * (size_t) ple_dim_ * sizeof(float), "pinned PLE embeddings");
        if (ple_direct_)
            h_ple_raw_ = (uint8_t*) hmalloc((size_t) rows_ * (size_t) ple_n_heads_ * ple_row_bytes_,
                                            "pinned PLE table rows");
        cudaStream_t pst = nullptr;
        ck(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking), "ple_stream");
        ple_stream_ = pst;
        cudaEvent_t pev = nullptr;
        ck(cudaEventCreateWithFlags(&pev, cudaEventDisableTiming), "ev_ple");
        ev_ple_ = pev;
    }

    if (ring > 0) {
        const size_t srows = (size_t) std::max(kv_stage_rows(), qsa_sel_cap_ + 64);
        q4_stage_srows_ = std::max((int) srows, opt_.prompt_batch > 0 ? opt_.prompt_batch : 2048);
        if (opt_.kv_format == KvFmt::kQ4_0) {
            q4_stage_k_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage K");
            q4_stage_v_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage V");
        }
        for (int b = 0; b < 2; ++b) {
            KvStage& S = kv_stage_[b];
            if (nvfp4_kv()) {
                S.k_nvfp4 = (uint8_t*) dmalloc(srows * nvfp4_row, "KV ping-pong k_nvfp4");
                S.v_nvfp4 = (uint8_t*) dmalloc(srows * nvfp4_row, "KV ping-pong v_nvfp4");
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                S.k_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong k_q4");
                S.v_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong v_q4");
                S.k_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong k_scales");
                S.v_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong v_scales");
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                S.k_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong k_scales");
                S.v_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong v_scales");
            } else {
                S.keys = (uint16_t*) dmalloc(srows * row, "KV ping-pong keys");
                S.vals = (uint16_t*) dmalloc(srows * row, "KV ping-pong vals");
            }
        }
        cudaStream_t kst = nullptr;
        ck(cudaStreamCreateWithFlags(&kst, cudaStreamNonBlocking), "kv_stream");
        kv_stream_ = kst;
        for (int b = 0; b < 2; ++b) {
            cudaEvent_t ev = nullptr, uev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "kv_ev");
            ck(cudaEventCreateWithFlags(&uev, cudaEventDisableTiming), "kv_use_ev");
            kv_ev_[b] = ev;
            kv_use_ev_[b] = uev;
        }
        cudaEvent_t sev = nullptr;
        ck(cudaEventCreateWithFlags(&sev, cudaEventDisableTiming), "kv_store_ev");
        kv_store_ev_ = sev;
        // Compute next attention CacheSlot in execution order (respecting looped core passes).
        std::vector<int> order;
        pass_ = 0;
        for (int il = lo_; il < hi_; il = next_layer(il)) {
            order.push_back(slot_of(il, pass_of(il)));
        }
        pass_ = 0;
        if (draft_ && (int) blocks_.size() > n_layer_ && runs(n_layer_)) order.push_back(n_layer_);
        for (size_t idx = 0; idx < order.size(); ++idx) {
            int next_s = -1;
            for (size_t j = idx + 1; j < order.size(); ++j) {
                const int sj = order[j];
                if (!blocks_[(size_t) slots_[(size_t) sj].il].gdn) {
                    next_s = sj;
                    break;
                }
            }
            slots_[(size_t) order[idx]].next_attn_slot = next_s;
        }
        if (qsa_sel_cap_ > 0) {
            h_sel_ids_ = (int32_t*) hmalloc((size_t) rows_ * (size_t) qsa_sel_cap_ * sizeof(int32_t), "QSA host sel_ids");
            h_sel_count_ = (int32_t*) hmalloc((size_t) rows_ * sizeof(int32_t), "QSA host sel_count");
            if (nvfp4_kv()) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * nvfp4_row, "QSA gather k_nvfp4");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * nvfp4_row, "QSA gather v_nvfp4");
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather k_q4");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather v_q4");
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * codes_row, "QSA gather k_codes");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * codes_row, "QSA gather v_codes");
                h_qsa_ks_ = hmalloc((size_t) qsa_sel_cap_ * scales_row, "QSA gather k_scales");
                h_qsa_vs_ = hmalloc((size_t) qsa_sel_cap_ * scales_row, "QSA gather v_scales");
            } else {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather keys");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather vals");
            }
        }
    }

    axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's rotary positions");
    blk_axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's indexer block rotary positions");
    h_axes_.resize((size_t) rows_ * 3);
    h_blk_axes_.resize((size_t) rows_ * 3);
#if !defined(STRATA_GPU_METAL)
    const size_t cnt_bytes =
        (size_t) std::max({16, (hc_lr_ + 31) / 32, (n_embd_ + 31) / 32}) * sizeof(unsigned);
    gr_q8_cnt_ = (unsigned*) dmalloc(cnt_bytes, "GR Q8_1 counters");
    zero_vram(gr_q8_cnt_, cnt_bytes);
    if (hc_lr_ % 32 == 0)
        gr_lo_q8_ = dmalloc(8 * kernels::native_q8_1_bytes(hc_lr_), "GR lo Q8_1 scratch");
#endif
    upload_loop_adapter();
}

void Qwen4::assign_scratch() {
    const size_t n = (size_t) buf_rows_;
    const size_t heads = n * (size_t) n_head_ * (size_t) head_dim_;
    const size_t kv = n * (size_t) n_kv_ * (size_t) head_dim_;

    // GR buffers (kept outside recurrent/attention union; gr_xn_ >= 2*hc_dim_ for MTP eh_concat even at buf_rows_==1)
    gr_xn_ = fbuf(std::max<size_t>(n, 2) * (size_t) hc_dim_);
    gr_gate_ = fbuf(n * (size_t) hc_dim_);
    gr_lo_inj_ = fbuf(n * (size_t) (hc_lr_ + hc_));
    gr_lo_ = fbuf(n * (size_t) hc_lr_);
    gr_inj_attn_ = fbuf(n * (size_t) hc_);
    gr_inj_ffn_ = fbuf(n * (size_t) hc_);

    // PLE prefetched embeddings stay live from begin_step() through blk.1
    if (has_ple_ && runs(ple_layer_)) {
        ple_emb_ = fbuf(n * (size_t) ple_dim_);
    }

    // Opt-in Looped Qwen4 carried buffers (live across core passes)
    loop_anchor_ = loop_anchor_home_ = nullptr;
    loop_s_prev_ = loop_s_prev_home_ = nullptr;
    loop_s_ref_ = loop_s_ref_home_ = nullptr;
    loop_taps_.clear();
    loop_taps_home_.clear();
    loop_next_taps_.clear();
    loop_next_taps_home_.clear();
    if (loop_on()) {
        loop_anchor_ = loop_anchor_home_ = fbuf(n * (size_t) hc_dim_);
        loop_s_prev_ = loop_s_prev_home_ = fbuf(n * (size_t) hc_dim_);
        if (loop_needs_s_ref()) loop_s_ref_ = loop_s_ref_home_ = fbuf(n * (size_t) hc_dim_);
        if (!loop_mixer_core_exit_) {
            const size_t nm = loop_dev_.mixers.size();
            loop_taps_.resize(nm, nullptr);
            loop_taps_home_.resize(nm, nullptr);
            loop_next_taps_.resize(nm, nullptr);
            loop_next_taps_home_.resize(nm, nullptr);
            for (size_t mi = 0; mi < nm; ++mi) {
                loop_taps_[mi] = loop_taps_home_[mi] = fbuf(n * (size_t) hc_dim_);
                loop_next_taps_[mi] = loop_next_taps_home_[mi] = fbuf(n * (size_t) hc_dim_);
            }
        }
    }

    // Disjoint phases: GDN vs Attention+QSA vs PLE temporaries vs Loop entry/mixer temporaries
    const std::array<size_t, 8> recurrent = {
        n * (size_t) (conv_dim_ + d_inner_),   // qkv_gate_
        n * (size_t) conv_dim_,                // proj_
        n * (size_t) conv_dim_,                // qkv_
        n * (size_t) d_inner_,                 // z_
        n * (size_t) (2 * v_heads_),           // beta_alpha_
        n * (size_t) v_heads_,                 // alpha_
        n * (size_t) v_heads_,                 // beta_
        n * (size_t) d_inner_                  // gated_
    };
    const size_t idx_q_sz = (idx_dim_ > 0 && !basinkv_on()) ? n * (size_t) idx_heads_ * (size_t) idx_dim_ : 0;
    const size_t idx_k_sz = (idx_dim_ > 0 && !basinkv_on()) ? n * (size_t) idx_dim_ : 0;
    const size_t sel_sz = (qsa_sel_cap_ > 0 && !basinkv_on()) ? n * (size_t) qsa_sel_cap_ : 0;
    const std::array<size_t, 12> attention = {
        2 * heads,                                                                  // qg_
        heads,                                                                      // q_
        kv,                                                                         // kraw_
        kv,                                                                         // k_
        kv,                                                                         // v_
        heads,                                                                      // att_
        buf_rows_ >= kStageRows ? heads + heads / 2 + 1 + 3 * n * n_head_ : 0,      // awork_
        idx_q_sz,                                                                   // idx_qraw_
        idx_q_sz,                                                                   // idx_q_
        idx_k_sz,                                                                   // idx_kraw_
        sel_sz,                                                                     // qsa_sel_ids_
        (qsa_sel_cap_ > 0 && !basinkv_on()) ? n : 0                                 // qsa_sel_count_
    };
    const auto layout = poly_scratch::plan(recurrent, attention);
    const size_t ple_tmp_need = (has_ple_ && runs(ple_layer_))
                                    ? (n * (size_t) hc_dim_ + n * (size_t) n_embd_ + 2 * n * (size_t) hc_dim_)
                                    : 0;
    const size_t loop_rank_max = (size_t) std::max({1, loop_entry_rank_, loop_mixer_rank_});
    const size_t loop_tmp_need =
        loop_on()
            ? (n * (size_t) (2 * hc_dim_) + n * (size_t) hc_dim_ + n * loop_rank_max + n * (size_t) (2 * hc_))
            : 0;
    float* arena = fbuf(std::max({layout.total, ple_tmp_need, loop_tmp_need}));
    auto at = [&](size_t off) { return arena != nullptr ? arena + off : nullptr; };

    qkv_gate_ = at(layout.a[0]);
    proj_ = at(layout.a[1]);
    qkv_ = at(layout.a[2]);
    z_ = at(layout.a[3]);
    beta_alpha_ = at(layout.a[4]);
    alpha_ = at(layout.a[5]);
    beta_ = at(layout.a[6]);
    gated_ = at(layout.a[7]);

    qg_ = at(layout.b[0]);
    q_ = at(layout.b[1]);
    kraw_ = at(layout.b[2]);
    k_ = at(layout.b[3]);
    v_ = at(layout.b[4]);
    att_ = at(layout.b[5]);
    if (buf_rows_ >= kStageRows) awork_ = at(layout.b[6]);
    idx_qraw_ = at(layout.b[7]);
    idx_q_ = at(layout.b[8]);
    idx_kraw_ = at(layout.b[9]);
    qsa_sel_ids_ = (int32_t*) at(layout.b[10]);
    qsa_sel_count_ = (int32_t*) at(layout.b[11]);

    if (has_ple_ && runs(ple_layer_)) {
        ple_k_ = at(0);
        ple_v_ = at(n * (size_t) hc_dim_);
        ple_gated_ = at(n * (size_t) hc_dim_ + n * (size_t) n_embd_);
        ple_conv_in_ = at(2 * n * (size_t) hc_dim_ + n * (size_t) n_embd_);
    }
    if (loop_on()) {
        loop_cat_ = at(0);
        loop_delta_ = at(n * (size_t) (2 * hc_dim_));
        loop_lo_ = at(n * (size_t) (3 * hc_dim_));
        loop_stats_ = at(n * (size_t) (3 * hc_dim_) + n * loop_rank_max);
    } else {
        loop_cat_ = loop_delta_ = loop_lo_ = loop_stats_ = nullptr;
    }

#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    score_ = fbuf(score_floats_);
#endif
    if (buf_rows_ >= kStageRows && codes_read()) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * (size_t) head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
    if (kv_ring() > 0 || basinkv_on()) {
        part_out_ = fbuf(heads);
        part_ml_ = fbuf(4 * n * (size_t) n_head_);
    }

    if (gdn_mma_.initialize([&] {
#ifdef STRATA_POLY_GDN_MMA
            return gdn_mma_available(s_dim_, v_heads_, k_heads_);
#else
            return false;
#endif
        })) {
        std::fprintf(stderr, "strata-poly: Qwen4 STRATA_GDN_MMA: %s\n",
                     gdn_mma_.enabled() ? "prefill through chunked GDN MMA (sigmoid gate)"
                                        : "unchanged (unsupported shape, architecture or shared memory)");
    }

    const char* fa = std::getenv("STRATA_FATTN");
    if (buf_rows_ >= kStageRows && !(fa && std::atoi(fa) == 0) && !fattn_) {
        fattn_ = fattn_fits(head_dim_, n_head_, n_kv_, buf_rows_, score_floats_);
    }
    const char* fd = std::getenv("STRATA_FDEC");
    if (!(fd && std::atoi(fd) == 0) && !fdec_) {
        fdec_ = fdec_fits(head_dim_, n_head_, n_kv_, (int) opt_.max_context, score_floats_);
        fdec_from_ = fd && std::atoi(fd) == 1 ? 0 : 4096;
    }
    sg_ = fbuf(n);
}

void Qwen4::reset_call() {
    ple_prepared_rows_ = 0;
    ple_wait_needed_ = false;
    gr_deferred_write_ = false;
    df2_row_off_ = 0;
    pass_ = 0;
}

void Qwen4::on_copy_seq(int from, int to) {
    if (has_ple_ && runs(ple_layer_) && (size_t) from < ple_ring_.size() && (size_t) to < ple_ring_.size()) {
        ple_ring_[(size_t) to] = ple_ring_[(size_t) from];
    }
}

void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    if (gr_inj_ffn_) gr_inj_ffn_ += by * (ptrdiff_t) hc_;
    if (ple_emb_) ple_emb_ += by * (ptrdiff_t) ple_dim_;
    if (sg_) sg_ += by;
    if (loop_anchor_) loop_anchor_ += by * (ptrdiff_t) hc_dim_;
    if (loop_s_prev_) loop_s_prev_ += by * (ptrdiff_t) hc_dim_;
    if (loop_s_ref_) loop_s_ref_ += by * (ptrdiff_t) hc_dim_;
    for (float*& p : loop_taps_) if (p) p += by * (ptrdiff_t) hc_dim_;
    for (float*& p : loop_next_taps_) if (p) p += by * (ptrdiff_t) hc_dim_;
    df2_row_off_ += (int) by;
}

int Qwen4::loop_carry_blocks() const {
    if (!loop_on()) return 0;
    int k = 2;  // anchor + s_prev
    if (loop_needs_s_ref()) ++k;
    if (!loop_mixer_core_exit_) k += 2 * (int) loop_dev_.mixers.size();
    return k;
}

int Qwen4::carry_rows() const {
    return (!split_ && loop_on()) ? loop_carry_blocks() * hc_ : 0;
}

void Qwen4::carry_at(float* at) {
    if (!loop_on()) return;
    const size_t blk_floats = (size_t) rows_ * (size_t) hc_dim_;
    size_t idx = 0;
    loop_anchor_ = at ? at + (idx++) * blk_floats : loop_anchor_home_;
    loop_s_prev_ = at ? at + (idx++) * blk_floats : loop_s_prev_home_;
    if (loop_needs_s_ref()) loop_s_ref_ = at ? at + (idx++) * blk_floats : loop_s_ref_home_;
    if (!loop_mixer_core_exit_) {
        for (size_t mi = 0; mi < loop_taps_.size(); ++mi)
            loop_taps_[mi] = at ? at + (idx++) * blk_floats : loop_taps_home_[mi];
        for (size_t mi = 0; mi < loop_next_taps_.size(); ++mi)
            loop_next_taps_[mi] = at ? at + (idx++) * blk_floats : loop_next_taps_home_[mi];
    }
}

float* Qwen4::carried(int i) {
    if (!loop_on() || split_) return nullptr;
    const int blk = i / hc_;
    const int sub = i % hc_;
    float* base = nullptr;
    int k = 0;
    if (blk == k++) base = loop_anchor_;
    else if (blk == k++) base = loop_s_prev_;
    else if (loop_needs_s_ref() && blk == k++) base = loop_s_ref_;
    else if (!loop_mixer_core_exit_) {
        const int nm = (int) loop_taps_.size();
        if (blk >= k && blk < k + nm) base = loop_taps_[(size_t) (blk - k)];
        else if (blk >= k + nm && blk < k + 2 * nm) base = loop_next_taps_[(size_t) (blk - k - nm)];
    }
    return base ? base + (size_t) sub * (size_t) rows_ * (size_t) n_embd_ : nullptr;
}

void Qwen4::begin_step(const int32_t* tokens, int n) {
    if (df2_ && df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
    if (!has_ple_ || !runs(ple_layer_)) return;
    prepare_ple(tokens, n, n >= kStageRows, n < kStageRows);
    ple_prepared_rows_ = n;
}

// ---- Fused Gated Residual ----

void Qwen4::gr_finish(const GrWeights& w, bool q_first, float* out_mixed, void* out_xq, float* out_inj, int n) {
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const bool q_up = needs_q8(w.up) && (hc_lr_ % 32 == 0);
    void* lo_xq_buf = q_up ? q8_ : nullptr;

#if !defined(STRATA_GPU_METAL)
    bool down_done = false;
    if (n >= 1 && n <= 8 && gr_q8_cnt_) {
        void* const dst_lo_q8 = q_up ? gr_lo_q8_ : nullptr;
        if (w.down_inject.p && w.down_inject.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down_inject.type, w.down_inject.p,
                                              q_first ? q8_ : nullptr, gr_xn_,
                                              gr_lo_, dst_lo_q8, out_inj, gr_q8_cnt_,
                                              hc_dim_, hc_lr_, hc_, true, n, st_);
            if (down_done) lo_xq_buf = dst_lo_q8;
        } else if (!w.down_inject.p && w.down.p && !w.inject.p && w.down.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down.type, w.down.p,
                                              q_first ? q8_ : nullptr, gr_xn_,
                                              gr_lo_, dst_lo_q8, nullptr, gr_q8_cnt_,
                                              hc_dim_, hc_lr_, hc_, false, n, st_);
            if (down_done) lo_xq_buf = dst_lo_q8;
        }
    }
    if (!down_done)
#endif
    {
        if (w.down_inject.p) {
            lin(w.down_inject, gr_xn_, gr_lo_inj_, n, q_first ? q8_ : nullptr);
            q4_gr_split_silu_quant(gr_lo_inj_, gr_lo_, lo_xq_buf, out_inj, hc_lr_, hc_, n, st_);
        } else {
            lin(w.down, gr_xn_, gr_lo_, n, q_first ? q8_ : nullptr);
            if (w.inject.p && out_inj)
                lin(w.inject, gr_xn_, out_inj, n, (q_first && needs_q8(w.inject)) ? q8_ : nullptr);
            q4_gr_silu_quant(gr_lo_, lo_xq_buf, hc_lr_, hc_, n, st_);
        }
    }

#if !defined(STRATA_GPU_METAL)
    if (n >= 1 && n <= 8 && w.up.p && w.up.scale == 1.0f &&
        q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, lo_xq_buf, gr_lo_, gr_xn_, out_mixed, out_xq, gr_q8_cnt_,
                                 n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#else
    if (q_up && w.up.scale == 1.0f && opt_.metal_optimize &&
        q4_gr_up_gate_mean_quant(w.up.p, (int) w.up.type, lo_xq_buf, gr_xn_, out_mixed, out_xq, n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#endif
    lin(w.up, gr_lo_, gr_gate_, n, lo_xq_buf);
    q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
}

void Qwen4::gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n) {
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
    q4_gr_norm_quant(r_in, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr, n_embd_, hc_, n, rms_eps_, st_);
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n);
}

void Qwen4::gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                                float* out_mixed, void* out_xq, float* out_inj, int n) {
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
    q4_gr_write_norm_quant(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr,
                           n_embd_, hc_, n, rms_eps_, st_);
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n);
}

// ---- PLE N-gram Engram (blk.1) ----

void Qwen4::prepare_ple(const int32_t* tokens, int n, bool async_stream, bool direct_metal) {
    if (!has_ple_ || !runs(ple_layer_) || n <= 0) return;
    if (ple_inflight_) {
        ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple sync");
        ple_inflight_ = false;
    }

    auto hash_token = [&](int t, int32_t tok0, auto&& get_prev) {
        int64_t ctx[8];
        ctx[0] = (int64_t) tok0;
        bool cut = false;
        for (int s = 1; s < ple_ngram_; ++s) {
            const int32_t pt = cut ? -1 : get_prev(s);
            cut = cut || pt < 0 || pt == ple_eos_;
            ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
        }
        int64_t* dst = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        for (int ng = 2; ng <= ple_ngram_; ++ng) {
            uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
            for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
            const int base = (ng - 2) * ple_per_gram_;
            for (int g = 0; g < ple_per_gram_; ++g) {
                const int h = base + g;
                dst[h] = (int64_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
            }
        }
    };

    if (rows_of_) {
        std::vector<int32_t> cur((size_t) n);
        for (int r = 0; r < n; ++r) cur[(size_t) r] = tokens[r];
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            const int64_t p = rows_of_[r].pos;
            hash_token(r, cur[(size_t) r], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (r > 0 && rows_of_[r - 1].seq == seq && rows_of_[r - 1].pos == pp) return cur[(size_t) (r - 1)];
                return ple_ring_[(size_t) seq][(size_t) (pp & (kPleRing - 1))];
            });
        }
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            const int64_t p = rows_of_[r].pos;
            ple_ring_[(size_t) seq][(size_t) (p & (kPleRing - 1))] = cur[(size_t) r];
        }
    } else {
        std::vector<int32_t> cur((size_t) n);
        for (int t = 0; t < n; ++t) cur[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
        auto& rg = ple_ring_[(size_t) bound_];
        for (int t = 0; t < n; ++t) {
            const int64_t p = pos_ + t;
            hash_token(t, cur[(size_t) t], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (pp >= pos_) return cur[(size_t) (pp - pos_)];
                return rg[(size_t) (pp & (kPleRing - 1))];
            });
        }
        const int first_save = std::max(0, n - kPleRing);
        for (int t = first_save; t < n; ++t) rg[(size_t) ((pos_ + t) & (kPleRing - 1))] = cur[(size_t) t];
    }

#if defined(STRATA_GPU_METAL)
    // On unified memory, begin_step() runs immediately after cudaStreamSynchronize(st_), so small
    // PLE embeddings can be written directly into ple_emb_'s shared host view with zero copy2/event sync.
    float* direct_dst = (direct_metal && n < kStageRows && !async_stream)
                            ? static_cast<float*>(gpu::host_view(ple_emb_))
                            : nullptr;
#else
    (void) direct_metal;
    float* direct_dst = nullptr;
#endif
    float* emb_dst = direct_dst ? direct_dst : h_ple_emb_;
#if !defined(STRATA_GPU_METAL)
    if (ple_direct_) {
        // the whole step's rows at once: the reader dedupes them, sorts them by page and runs its reads on its
        // io thread, and collect blocks only for the ones the disk still owes - the same issue/collect pair the
        // Flash Next engine runs for its own n-gram PLE, over the same table layout
        ple_drain_ahead();   // the rows read ahead are in the row cache now
        // a prompt's (read_begins()), only while this call is that read's: another sequence, or tokens that are not
        // the read's (a read given up, then another request), and what it asked for is dropped
        if (!ple_pr_tok_.empty()) {
            const int64_t end = ple_pr_pos0_ + (int64_t) ple_pr_tok_.size();
            bool same = !rows_of_ && bound_ == ple_pr_seq_ && pos_ >= ple_pr_pos0_ && pos_ + n <= end;
            for (int t = 0; same && t < n; ++t) {
                const int32_t want = image_at(pos_ + t) ? ple_img_ : tokens[t];
                same = ple_pr_tok_[(size_t) (pos_ + t - ple_pr_pos0_)] == want;
            }
            if (!same) ple_ahead_reset();
        }
        if (!ple_pr_.empty() || ple_pr_next_ < ple_pr_pos0_ + (int64_t) ple_pr_tok_.size()) {   // a prompt's (read_begins())
            ple_prompt_drain(pos_ + n);
            const int64_t pr_end = ple_pr_pos0_ + (int64_t) ple_pr_tok_.size();
            if (pos_ >= ple_pr_pos0_ && pos_ < pr_end) ple_prompt_issue(pos_ + n + kPleAheadToks);
            if (ple_pr_.empty() && ple_pr_next_ >= pr_end) {   // the read's rows are all in
                ple_pr_tok_.clear();
                ple_pr_asked_.clear();
                ple_pr_seq_ = -1;
            }
        }
        std::vector<uint32_t> asked((size_t) n * (size_t) ple_n_heads_);
        for (size_t i = 0; i < asked.size(); ++i) asked[i] = (uint32_t) ple_idx_[i];
        const strata::ngram::PleReader::Ticket tk = ple_reader_->issue(asked.data(), asked.size(), h_ple_raw_);
        std::string err;
        if (!ple_reader_->collect(tk, err))
            throw std::runtime_error("qwen4: the direct PLE table read failed: " + err);
    }
#endif
    auto dequant_tok = [&](int t) {
        const int64_t* idx = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        float* dst = emb_dst + (size_t) t * (size_t) ple_dim_;
        for (int h = 0; h < ple_n_heads_; ++h) {
            const uint8_t* src = ple_direct_
                                     ? h_ple_raw_ + ((size_t) t * (size_t) ple_n_heads_ + (size_t) h) * ple_row_bytes_
                                     : ple_table_ + (size_t) idx[h] * ple_row_bytes_;
            type_to_floats(ple_type_, src, dst + (size_t) h * (size_t) ple_head_dim_, ple_head_dim_);
        }
    };
    if (n >= 4 && workers_) workers_->run(n, dequant_tok);
    else for (int t = 0; t < n; ++t) dequant_tok(t);

    if (direct_dst) {
        ple_inflight_ = false;
        ple_wait_needed_ = false;
        return;
    }

    const size_t bytes = (size_t) n * (size_t) ple_dim_ * sizeof(float);
    if (n < kStageRows) {
        copy2(h_ple_emb_, ple_emb_, n * ple_dim_, nullptr, nullptr, 0, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
    } else if (async_stream && ple_stream_) {
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(ple_stream_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(ple_stream_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = true;
    } else {
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(st_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
    }
}

#if !defined(STRATA_GPU_METAL)   // the --ple-direct reader's read-ahead (the reader is not on Metal)
void Qwen4::ple_read_ahead(int32_t token, int64_t pos) {
    if (!ple_direct_ || !ple_ahead_ || rows_of_ || ple_ahead_raw_.empty()) return;
    const int64_t at = pos - pos_;
    if (at < 0 || at >= kPleAhead) return;   // (the window's first kPleAhead tokens only)
    const int i = (int) at;
    if (i == 0) {   // a new window: whatever the last round asked for has been taken or is not wanted
        ple_drain_ahead();
        ple_ahead_next_ = 0;
    }
    // the window's tokens in order, from its first: the rows of each need the two before it
    if (i != ple_ahead_next_ || ple_ahead_n_ >= kPleAhead) return;
    const int32_t cur = image_at(pos) ? ple_img_ : token;
    ple_ahead_tok_[i] = cur;
    ++ple_ahead_next_;
    // prepare_ple()'s hash of a token, its earlier tokens from the window read ahead so far and then the ring
    const auto& rg = ple_ring_[(size_t) bound_];
    int64_t ctx[8];
    ctx[0] = (int64_t) cur;
    bool cut = false;
    for (int s = 1; s < ple_ngram_; ++s) {
        const int64_t pp = pos - s;
        int32_t pt = -1;
        if (pp >= pos_) pt = ple_ahead_tok_[(size_t) (pp - pos_)];
        else if (pp >= 0) pt = rg[(size_t) (pp & (kPleRing - 1))];
        pt = cut ? -1 : pt;
        cut = cut || pt < 0 || pt == ple_eos_;
        ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
    }
    uint32_t asked[64];
    if (ple_n_heads_ > 64) return;
    for (int ng = 2; ng <= ple_ngram_; ++ng) {
        uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
        const int base = (ng - 2) * ple_per_gram_;
        for (int g = 0; g < ple_per_gram_; ++g) {
            const int h = base + g;
            asked[h] = (uint32_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
        }
    }
    uint8_t* land = ple_ahead_raw_.data() + (size_t) ple_ahead_n_ * (size_t) ple_n_heads_ * ple_row_bytes_;
    ple_ahead_tk_[ple_ahead_n_++] = ple_reader_->issue(asked, (size_t) ple_n_heads_, land);
}

// A prompt read's rows: read() hands over all its tokens before the first call, and the reader fetches them in
// chunks while the first layers run; each call's prepare_ple() waits for the chunks it needs and finds the rows in the
// row cache.  Only with the Direct reader and one sequence (read() has no co-reads then).

void Qwen4::read_begins(const int32_t* tokens, int n) {
    if (!ple_direct_ || !ple_ahead_ || !has_ple_ || !runs(ple_layer_) || n < 2) return;
    ple_ahead_reset();
    ple_pr_seq_ = bound_;
    ple_pr_tok_.resize((size_t) n);
    for (int t = 0; t < n; ++t) ple_pr_tok_[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
    ple_pr_pos0_ = ple_pr_next_ = pos_;
    ple_prompt_issue(pos_ + std::min(n, kPleAheadToks));
}

void Qwen4::ple_prompt_issue(int64_t to) {
    const int64_t end = std::min<int64_t>(to, ple_pr_pos0_ + (int64_t) ple_pr_tok_.size());
    const auto& rg = ple_ring_[(size_t) bound_];
    std::vector<uint32_t> asked;
    while (ple_pr_next_ < end) {
        const int64_t p0 = ple_pr_next_;
        const int m = (int) std::min<int64_t>(kPleChunk, end - p0);
        asked.clear();
        asked.reserve((size_t) m * (size_t) ple_n_heads_);
        for (int t = 0; t < m; ++t) {   // prepare_ple()'s hash, the earlier tokens from the read and then the ring
            const int64_t p = p0 + t;
            int64_t ctx[8];
            ctx[0] = (int64_t) ple_pr_tok_[(size_t) (p - ple_pr_pos0_)];
            bool cut = false;
            for (int s = 1; s < ple_ngram_; ++s) {
                const int64_t pp = p - s;
                int32_t pt = -1;
                if (pp >= ple_pr_pos0_) pt = ple_pr_tok_[(size_t) (pp - ple_pr_pos0_)];
                else if (pp >= 0) pt = rg[(size_t) (pp & (kPleRing - 1))];
                pt = cut ? -1 : pt;
                cut = cut || pt < 0 || pt == ple_eos_;
                ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
            }
            for (int ng = 2; ng <= ple_ngram_; ++ng) {
                uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
                for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
                const int base = (ng - 2) * ple_per_gram_;
                for (int g = 0; g < ple_per_gram_; ++g) {
                    const int h = base + g;
                    const uint32_t row = (uint32_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
                    // each row once a read: the reader merges the reads of one issue() only, and a chunk's rows reach
                    // the row cache when it is collected, so rows the chunks before asked for would be read again
                    if (ple_pr_asked_.insert(row).second) asked.push_back(row);
                }
            }
        }
        ple_pr_next_ = p0 + m;
        if (asked.empty()) continue;   // every row asked for by an earlier chunk
        PleChunk& c = ple_pr_.emplace_back();
        c.p0 = p0;
        c.raw.resize(asked.size() * ple_row_bytes_);
        c.tk = ple_reader_->issue(asked.data(), asked.size(), c.raw.data());
    }
}

void Qwen4::ple_prompt_drain(int64_t end) {
    std::string err;   // a failed read fails the reader: the call's own read reports it
    while (!ple_pr_.empty() && ple_pr_.front().p0 < end) {
        (void) ple_reader_->collect(ple_pr_.front().tk, err);
        ple_pr_.pop_front();
    }
}

void Qwen4::ple_drain_ahead() {
    std::string err;   // a failed read fails the reader: the window's own read reports it
    const int n = ple_ahead_n_;
    ple_ahead_n_ = 0;
    for (int k = 0; k < n; ++k) (void) ple_reader_->collect(ple_ahead_tk_[k], err);
}

void Qwen4::ple_ahead_reset() {
    if (ple_reader_) {
        ple_drain_ahead();
        ple_prompt_drain(INT64_MAX);
    }
    ple_ahead_next_ = 0;
    ple_pr_tok_.clear();
    ple_pr_asked_.clear();
    ple_pr_pos0_ = ple_pr_next_ = 0;
    ple_pr_seq_ = -1;
}
#endif

void Qwen4::ple(Block& B, int n) {
    if (!recording_) {
        if (ple_prepared_rows_ >= n) {
            if (ple_wait_needed_) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ple_, 0), "wait ple");
                ple_wait_needed_ = false;
            }
            ple_prepared_rows_ -= n;
        } else {
            prepare_ple(tok_, n, false);
            ple_prepared_rows_ = 0;
        }
    }
    lin_pair(B.ple_key, B.ple_value, ple_emb_, ple_k_, ple_v_, n, nullptr);
    q4_ple_gate_norm(ple_k_, ple_v_, r_, fp(B.ple_norm_key), fp(B.ple_norm_query), fp(B.ple_norm_conv),
                     ple_gated_, ple_conv_in_, n_embd_, hc_, n, rms_eps_, st_);
    if (rows_of_) {
        SeqStates ss;
        for (int i = 0, m; i < n && ss.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            ss.first[ss.n] = i;
            ss.rows[ss.n] = m;
            ss.state[ss.n] = seq_state(s, B.ple_hist);
            ss.snap[ss.n++] = snap ? snap + (B.ple_hist - state_) : nullptr;
        }
        if (n <= SeqStates::kMax) {
            q4_ple_conv_res_seqs(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), ss, r_, hc_dim_, ple_conv_k_, ple_dil_, st_);
        } else {
            for (int i = 0, m; i < n; i += m) {
                const int s = rows_of_[i].seq;
                m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
                float* snap = rows_of_[i].snap;
                const size_t off = (size_t) i * (size_t) hc_dim_;
                q4_ple_conv_res(ple_conv_in_ + off, ple_gated_ + off, fp(B.ple_conv1d),
                                seq_state(s, B.ple_hist), r_ + off, hc_dim_, ple_conv_k_, ple_dil_, m, st_,
                                snap ? snap + (B.ple_hist - state_) : nullptr, rec_n_, snap ? 1u : 0u);
            }
        }
    } else {
        q4_ple_conv_res(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, r_, hc_dim_, ple_conv_k_, ple_dil_,
                        n, st_, snap_bits_ ? snap_at_ + (B.ple_hist - state_) : nullptr, rec_n_, snap_bits_);
    }
}

// ---- PLE Background Page Warmup & Mixed-Type Projection Helper ----

void Qwen4::on_loaded() {
    if (has_ple_ && runs(ple_layer_)) start_ple_warmer();
}

void Qwen4::start_ple_warmer() {
    if (!has_ple_ || !ple_table_ || ple_table_rows_ == 0 || ple_row_bytes_ == 0 || ple_warmer_.joinable()) return;
    const size_t total = saturating_mul_sz((size_t) ple_table_rows_, ple_row_bytes_);
    const size_t avail = host_ram_available();
    const size_t pending_cold = pending_cold_expert_ram_bytes();
    // Only warm once load() has finished sizing VRAM/RAM experts and only when the host comfortably
    // holds the entire PLE table alongside pending cold routed experts plus >= 4 GiB headroom.
    if (!should_warm_ple_table(avail, total, pending_cold)) return;
    ple_warm_stop_.store(false, std::memory_order_relaxed);
    const uint8_t* base = ple_table_;
    ple_warmer_ = std::thread([this, base, total] {
        constexpr size_t kChunk = size_t(4) << 20;
        volatile uint8_t sink = 0;
        for (size_t off = 0; off < total; off += kChunk) {
            if (ple_warm_stop_.load(std::memory_order_relaxed)) break;
            const size_t len = std::min(kChunk, total - off);
#if defined(__linux__)
            const uintptr_t a = (uintptr_t) (base + off) & ~uintptr_t(4095);
            const uintptr_t b = (uintptr_t) (base + off + len);
            if (b > a) (void) madvise((void*) a, b - a, MADV_WILLNEED);
#endif
            for (size_t i = 0; i < len; i += 4096) sink ^= base[off + i];
        }
        (void) sink;
    });
}

void Qwen4::stop_ple_warmer() {
    ple_warm_stop_.store(true, std::memory_order_relaxed);
    if (ple_warmer_.joinable()) ple_warmer_.join();
}

bool Qwen4::lin_mixed(const Dev* const* ws, float* const* ys, int count, int n) {
#if defined(STRATA_GPU_METAL)
    (void) ws;
    (void) ys;
    (void) count;
    (void) n;
    return false;
#else
    if (!xq_ || n < 1 || n > 8 || count < 2 || count > 8) return false;
    const int n_in = ws[0]->n_in;
    kernels::NativeMmvqMany m{};
    int types[8];
    bool same_type = true;
    const int b6 = kernels::native_mmvq_b6_rows();
    bool has_large_b6 = false;
    for (int i = 0; i < count; ++i) {
        const Dev* w = ws[i];
        if (!w || !w->p || w->type == kTypeF32 || w->type == kTypeBF16 || w->scale != 1.0f || w->n_in != n_in)
            return false;
        const int tp = (int) w->type;
        if (b6 > 0 && n >= 2 && w->n_out >= 1024 && (tp == 12 || tp == 13 || tp == 14 || tp == 23))
            has_large_b6 = true;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq_;
        m.y[i] = ys[i];
        m.n_out[i] = w->n_out;
        types[i] = tp;
        same_type = same_type && (tp == types[0]);
    }
    m.count = count;
    if (n == 1) {
        if (same_type && kernels::native_mmvq_many_fits(types[0], m, n_in)) {
            kernels::native_mmvq_many(types[0], m, n_in, st_);
            return true;
        }
        if (kernels::native_mmvq_mixed_fits(types, m, n_in))
            return kernels::native_mmvq_mixed(types, m, n_in, st_);
        return false;
    }
    if (count == 2 && same_type &&
        kernels::native_mmvq_pair(types[0], m.w[0], m.w[1], xq_, m.y[0], m.y[1], n_in, m.n_out[0], n, st_, m.n_out[1]))
        return true;
    if (!has_large_b6 && kernels::native_mmvq_mixed_rows_fits(types, m, n_in, n))
        return kernels::native_mmvq_mixed_rows(types, m, n_in, n, st_);
    return false;
#endif
}

// ---- Gated Delta Net (sigmoid output gate) ----

void Qwen4::gdn(Block& B, CacheSlot& S, int n) {
    // Fast fused decode/verify path (n < 16, merged qkv_gate + beta_alpha, s_dim == 128, single sequence):
    // replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + B.wo Q8_1 quant
    // (8 launches -> 3 launches, eliminating 150 launches/step and all intermediate split/quant DRAM traffic).
    if (!rows_of_ && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && n < 16) {
        const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
        float* ys[2] = {qkv_gate_, beta_alpha_};
        if (!lin_mixed(ws, ys, 2, n)) {
            lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
            lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
        }
        const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                          !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                          (d_inner_ % 32 == 0);
        q4_gdn_decode_fused(qkv_gate_, beta_alpha_, fp(B.conv), S.past, qkv_, alpha_, beta_,
                            fp(B.dt), fp(B.a), S.s, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                            s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                            snap_bits_ ? snap_at_ + (S.past - state_) : nullptr,
                            snap_bits_ ? snap_at_ + (S.s - state_) : nullptr,
                            rec_n_, snap_bits_);
        lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
        return;
    }

    float* proj = proj_;
    float* z = z_;
    if (B.wqkv_gate.p) {
        lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
        if (n == 1) {
            proj = qkv_gate_;
            z = qkv_gate_ + conv_dim_;
        } else {
            q4_split_2d(qkv_gate_, proj_, z_, conv_dim_, d_inner_, n, st_);
        }
    } else {
        lin_pair(B.wqkv, B.wz, xn_, proj_, z_, n, xq_);
    }

    float* alpha = alpha_;
    float* beta = beta_;
    if (B.beta_alpha.p) {
        lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
        // CRITICAL: ssm_beta_alpha.weight stores beta FIRST [0..v_heads-1], alpha SECOND [v_heads..2*v_heads-1]!
        if (n == 1) {
            beta = beta_alpha_;
            alpha = beta_alpha_ + v_heads_;
        } else {
            q4_split_2d(beta_alpha_, beta_, alpha_, v_heads_, v_heads_, n, st_);
        }
    } else {
        lin_pair(B.alpha, B.beta, xn_, alpha_, beta_, n, xq_);
    }

    if (rows_of_) {
#if !defined(STRATA_GPU_METAL)
        SeqStates conv, delta;
        for (int i = 0, m; i < n && conv.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            for (SeqStates* q : {&conv, &delta}) {
                q->first[q->n] = i;
                q->rows[q->n] = m;
            }
            conv.state[conv.n] = seq_state(s, S.past);
            conv.snap[conv.n++] = snap ? snap + (S.past - state_) : nullptr;
            delta.state[delta.n] = seq_state(s, S.s);
            delta.snap[delta.n++] = snap ? snap + (S.s - state_) : nullptr;
        }
        if (n <= SeqStates::kMax) {
            conv4_silu_seqs(proj, conv, fp(B.conv), qkv_, conv_dim_, st_);
            gdn_step_seqs_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), delta, z, fp(B.o_norm), gated_,
                                  s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            lin(B.wo, gated_, ao_, n);
            return;
        }
#endif
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            const size_t c = (size_t) i * conv_dim_, h = (size_t) i * v_heads_, d = (size_t) i * d_inner_;
            conv4_silu(proj + c, seq_state(s, S.past), fp(B.conv), qkv_ + c, conv_dim_, m, st_,
                       snap ? snap + (S.past - state_) : nullptr, rec_n_, snap ? 1u : 0u);
            gdn_step_sigmoid(qkv_ + c, alpha + h, beta + h, fp(B.dt), fp(B.a), seq_state(s, S.s), z + d,
                             fp(B.o_norm), gated_ + d, s_dim_, v_heads_, k_heads_, m, rms_eps_, st_,
                             snap ? snap + (S.s - state_) : nullptr, rec_n_, snap ? 1u : 0u);
        }
        lin(B.wo, gated_, ao_, n);
        return;
    }

    conv4_silu(proj, S.past, fp(B.conv), qkv_, conv_dim_, n, st_,
               snap_bits_ ? snap_at_ + (S.past - state_) : nullptr, rec_n_, snap_bits_);
#ifdef STRATA_POLY_GDN_MMA
    if (!(gdn_mma_.enabled() && !recording_ &&
          gdn_mma_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), S.s, z, fp(B.o_norm), gated_,
                               s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_bits_ != 0)))
#endif
    gdn_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), S.s, z, fp(B.o_norm), gated_,
                     s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                     snap_bits_ ? snap_at_ + (S.s - state_) : nullptr, rec_n_, snap_bits_);
    lin(B.wo, gated_, ao_, n);
}

// ---- IMRoPE positions (identical to Qwen3.5) ----

void Qwen4::turn_of(int64_t row, int32_t* thw) const {
    int64_t p = row;
    for (const Image& im : images_) {
        if (row < im.at) break;
        const int64_t ny = (im.n + im.nx - 1) / im.nx, span = std::max<int64_t>(im.nx, ny);
        if (row < im.at + im.n) {
            const int64_t k = row - im.at;
            thw[0] = (int32_t) (p - k);
            thw[1] = (int32_t) (p - k + k / im.nx);
            thw[2] = (int32_t) (p - k + k % im.nx);
            return;
        }
        p -= im.n - span;
    }
    thw[0] = thw[1] = thw[2] = (int32_t) p;
}

int64_t Qwen4::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

const int32_t* Qwen4::turns(int64_t pos, int n, int64_t* first) {
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

const int32_t* Qwen4::block_turns(int64_t pos, int n, int idx_block) {
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos - (idx_block - 1);
    });
    if (!pictures) return nullptr;
    for (int t = 0; t < n; ++t) {
        const int64_t p = pos + t;
        const int64_t first_p = std::max<int64_t>(0, p - (idx_block - 1));
        turn_of(first_p, h_blk_axes_.data() + (size_t) t * 3);
    }
    ck(cudaStreamSynchronize(cs(st_)), "block rotary positions");
    ck(cudaMemcpy(blk_axes_, h_blk_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
       "block rotary positions");
    return blk_axes_;
}

// ---- QSA / Full Attention & KV Cache ----

void Qwen4::idx_store_pool(Block& B, CacheSlot& S, int64_t pos, int n) {
    if (B.idx_block <= 0) return;
    int64_t first;
    turns(pos, n, &first);
    const int32_t* baxes = recording_ ? nullptr : block_turns(pos, n, B.idx_block);
    const long long* at = recording_ ? at_ : nullptr;
    q4_idx_store_pool(idx_kraw_, fp(B.idx_k_norm), S.idx_raw_ring, S.idx_pool,
                      idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_,
                      pos, first, n, rms_eps_, st_, at, baxes);
}

void Qwen4::attn_store(Block& B, CacheSlot& S, int64_t pos, int n, bool kv_proj_done) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    if (!kv_proj_done) {
        const Dev* ws[2] = {&B.wk, &B.wv};
        float* ys[2] = {kraw_, v_};
        if (!lin_mixed(ws, ys, 2, n)) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
    }
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                   nullptr, axes, sections_, at ? at + 1 : nullptr);
    if (basinkv_on()) {
        if (recording_ && !direct_) {
            if (n != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
            basinkv_->append_decode_token_graph_f32(S.basin_layer, k_, v_, at, st_);
        } else if (n == 1) {
            basinkv_->append_decode_token_f32(S.basin_layer, k_, v_, (int32_t) pos, st_);
        } else {
            basinkv_->append_prefill_chunk_f32(S.basin_layer, k_, v_, (int32_t) pos, n, st_);
        }
        return;
    }
    if (kv_ring() > 0) {
        store_ring(S, pos, n, k_, v_);
        return;
    }
    const int kv_stride = n_kv_ * head_dim_;
    if (nvfp4_kv()) {
#if !defined(STRATA_GPU_METAL)
        if (at)
            q4_kv_store_nvfp4_at(k_, v_, S.k_nvfp4, S.v_nvfp4, n_kv_, head_dim_, at, n, 0, st_);
        else
            q4_kv_store_nvfp4(k_, v_, S.k_nvfp4, S.v_nvfp4, n_kv_, head_dim_, pos, n, st_);
#endif
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        if (at) {
            store_q4_at(k_, S.k_q4, kv_stride, at, n, 0, st_);
            store_q4_at(v_, S.v_q4, kv_stride, at, n, 0, st_);
            dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, kv_stride, n, st_, at);
            dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, kv_stride, n, st_, at);
        } else {
            store_q4(k_, S.k_q4, kv_stride, pos, n, st_);
            store_q4(v_, S.v_q4, kv_stride, pos, n, st_);
            dequant_q4_to_q8(S.k_q4 + (size_t) pos * nb, S.k_codes + (size_t) pos * kv_stride,
                             S.k_scales + (size_t) pos * nb, kv_stride, n, st_);
            dequant_q4_to_q8(S.v_q4 + (size_t) pos * nb, S.v_codes + (size_t) pos * kv_stride,
                             S.v_scales + (size_t) pos * nb, kv_stride, n, st_);
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        if (at) {
            store_q8_at(k_, S.k_codes, S.k_scales, kv_stride, at, n, 0, st_, kv_rs_);
            store_q8_at(v_, S.v_codes, S.v_scales, kv_stride, at, n, 0, st_, kv_rs_);
        } else {
            store_q8(k_, S.k_codes, S.k_scales, kv_stride, pos, n, st_, kv_rs_);
            store_q8(v_, S.v_codes, S.v_scales, kv_stride, pos, n, st_, kv_rs_);
        }
    } else if (at) {
        store_f16_at(k_, S.keys, kv_stride, at, n, 0, st_);
        store_f16_at(v_, S.vals, kv_stride, at, n, 0, st_);
    } else {
        store_f16(k_, S.keys, kv_stride, pos, n, st_);
        store_f16(v_, S.vals, kv_stride, pos, n, st_);
    }
}

void Qwen4::store_ring(CacheSlot& B, int64_t pos, int n, const float* ks, const float* vs) {
    const int ring = kv_ring();
    const int kv_stride = n_kv_ * head_dim_;
    if (pos < prefetched_m_) prefetched_il_ = -1;
    if (nvfp4_kv()) {
#if !defined(STRATA_GPU_METAL)
        const size_t row = nvfp4_row_bytes();
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                q4_kv_store_nvfp4(kf, vf, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, p0, step, st_);
                if (B.h_k_nvfp4) {
                    ck(cudaMemcpyAsync(B.h_k_nvfp4 + (size_t) r0 * row, B.k_nvfp4 + (size_t) p0 * row,
                                       (size_t) step * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_nvfp4");
                    ck(cudaMemcpyAsync(B.h_v_nvfp4 + (size_t) r0 * row, B.v_nvfp4 + (size_t) p0 * row,
                                       (size_t) step * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_nvfp4");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                q4_kv_store_nvfp4(kf, vf, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, p0, n1, st_);
                q4_kv_store_nvfp4(kf + (size_t) n1 * kv_stride, vf + (size_t) n1 * kv_stride,
                                  B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, 0, n2, st_);
                if (B.h_k_nvfp4) {
                    ck(cudaMemcpyAsync(B.h_k_nvfp4 + (size_t) r0 * row, B.k_nvfp4 + (size_t) p0 * row,
                                       (size_t) n1 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_nvfp4 1");
                    ck(cudaMemcpyAsync(B.h_k_nvfp4 + (size_t) (r0 + n1) * row, B.k_nvfp4,
                                       (size_t) n2 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_nvfp4 2");
                    ck(cudaMemcpyAsync(B.h_v_nvfp4 + (size_t) r0 * row, B.v_nvfp4 + (size_t) p0 * row,
                                       (size_t) n1 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_nvfp4 1");
                    ck(cudaMemcpyAsync(B.h_v_nvfp4 + (size_t) (r0 + n1) * row, B.v_nvfp4,
                                       (size_t) n2 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_nvfp4 2");
                }
            }
        }
#endif
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min({ring, n - s0, q4_stage_srows_});
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            store_q4(kf, q4_stage_k_, kv_stride, 0, step, st_);
            store_q4(vf, q4_stage_v_, kv_stride, 0, step, st_);
            if (p0 + step <= ring) {
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_k_ + (size_t) n1 * nb, B.k_codes, B.k_scales, kv_stride, n2, st_);
                dequant_q4_to_q8(q4_stage_v_ + (size_t) n1 * nb, B.v_codes, B.v_scales, kv_stride, n2, st_);
            }
            if (B.h_k_q4) {
                ck(cudaMemcpyAsync((uint8_t*) B.h_k_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_k_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_q4");
                ck(cudaMemcpyAsync((uint8_t*) B.h_v_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_v_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_q4");
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, step, st_);
                store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, step, st_);
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * crow, (size_t) step * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * srow, (size_t) step * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * crow, (size_t) step * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * srow, (size_t) step * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, n1, st_);
                store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, n1, st_);
                store_q8(kf + (size_t) n1 * kv_stride, B.k_codes, B.k_scales, kv_stride, 0, n2, st_);
                store_q8(vf + (size_t) n1 * kv_stride, B.v_codes, B.v_scales, kv_stride, 0, n2, st_);
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * crow, (size_t) n1 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) (r0 + n1) * crow,
                                       (const uint8_t*) B.k_codes, (size_t) n2 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * srow, (size_t) n1 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) (r0 + n1) * srow,
                                       (const uint8_t*) B.k_scales, (size_t) n2 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * crow, (size_t) n1 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) (r0 + n1) * crow,
                                       (const uint8_t*) B.v_codes, (size_t) n2 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * srow, (size_t) n1 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) (r0 + n1) * srow,
                                       (const uint8_t*) B.v_scales, (size_t) n2 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 2");
                }
            }
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                store_f16(kf, B.keys, kv_stride, p0, step, st_);
                store_f16(vf, B.vals, kv_stride, p0, step, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                store_f16(kf, B.keys, kv_stride, p0, n1, st_);
                store_f16(vf, B.vals, kv_stride, p0, n1, st_);
                store_f16(kf + (size_t) n1 * kv_stride, B.keys, kv_stride, 0, n2, st_);
                store_f16(vf + (size_t) n1 * kv_stride, B.vals, kv_stride, 0, n2, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.keys, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.vals, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 2");
                }
            }
        }
    }
    if (kv_store_ev_) ck(cudaEventRecord((cudaEvent_t) kv_store_ev_, cs(st_)), "kv_store_ev");
}

void Qwen4::start_kv_stage_dma(const CacheSlot& B, int buf, int64_t row0, int m, bool wait_store) {
    if (m <= 0) return;
    if (wait_store && kv_store_ev_) ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_store_ev_, 0), "wait kv store");
    ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_use_ev_[buf], 0), "wait kv stage free");
    KvStage& S = kv_stage_[buf];
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        ck(cudaMemcpyAsync(S.k_nvfp4, B.h_k_nvfp4 + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_nvfp4");
        ck(cudaMemcpyAsync(S.v_nvfp4, B.h_v_nvfp4 + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_nvfp4");
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        ck(cudaMemcpyAsync(S.k_q4, (const uint8_t*) B.h_k_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_q4");
        ck(cudaMemcpyAsync(S.v_q4, (const uint8_t*) B.h_v_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_q4");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.k_codes, (const uint8_t*) B.h_k_codes + (size_t) row0 * crow, (size_t) m * crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_codes");
        ck(cudaMemcpyAsync(S.k_scales, (const uint8_t*) B.h_k_scales + (size_t) row0 * srow, (size_t) m * srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_scales");
        ck(cudaMemcpyAsync(S.v_codes, (const uint8_t*) B.h_v_codes + (size_t) row0 * crow, (size_t) m * crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_codes");
        ck(cudaMemcpyAsync(S.v_scales, (const uint8_t*) B.h_v_scales + (size_t) row0 * srow, (size_t) m * srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_scales");
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.keys, (const uint8_t*) B.h_keys + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage keys");
        ck(cudaMemcpyAsync(S.vals, (const uint8_t*) B.h_vals + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage vals");
    }
    ck(cudaEventRecord((cudaEvent_t) kv_ev_[buf], cs(kv_stream_)), "kv stage ready");
}

void Qwen4::prefetch_layer(int il, int n) {
    const int ring = kv_ring();
    if (ring <= 0 || rows_of_ || recording_ || shared_ahead_) return;
    const Block& B = blocks_[(size_t) il];
    const CacheSlot& S = active_slot(il);
    if (!B.gdn || S.next_attn_slot < 0 || pos_ + n <= ring) return;
    // Only prefetch linear cold chunks when the target attention layer will take the dense path.
    const CacheSlot& NS = slots_[(size_t) S.next_attn_slot];
    const Block& NB = blocks_[(size_t) NS.il];
    if (NB.idx_block > 0 && pos_ + n > qsa_dense_limit(NB.idx_block)) return;
    const int64_t cold = pos_ + n - ring;
    const int m0 = (int) std::min<int64_t>(cold, kv_stage_rows());
    if (prefetched_il_ == S.next_attn_slot && prefetched_m_ == m0) return;
    if (m0 <= pos_) {
        start_kv_stage_dma(NS, 0, 0, m0, false);
        prefetched_il_ = S.next_attn_slot;
        prefetched_m_ = m0;
    }
}

void Qwen4::attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                       bool whole, float* out, float* ml_out, bool fd) {
    const bool q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (n >= kStageRows) {
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q, kc, vc, pos, n, score_, score_floats_, awork_, out, head_dim_, n_head_, n_kv_,
                     attn_scale_, st_, 0, 0, whole, kq8, vq8, kw, vw, q8 ? work_halves_ : 0, nullptr, ml_out);
        return;
    }
    if (!(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                              score_floats_, st_, whole, ml_out)
                    : fdec_f16(q, kc, vc, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                               score_floats_, st_, whole, ml_out))))
        attend(q, kc, vc, pos, n, score_, chunk_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, whole,
               nullptr, 0, score_floats_, kq8, vq8, nullptr, score_floats_, ml_out);
}

void Qwen4::attn_stream_dense(CacheSlot& B, int slot_idx, int64_t pos, int n, const float* q, float* out) {
    const int ring = kv_ring();
#if !defined(STRATA_GPU_METAL)
    if (nvfp4_kv()) {
        if (pos + n <= ring) {
            if (n >= kStageRows && fattn_ &&
                fattn_nvfp4(q, B.k_nvfp4, B.v_nvfp4, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                            score_floats_, st_))
                return;
            q4_attend_nvfp4(q, B.k_nvfp4, B.v_nvfp4, pos, n, out, score_, score_floats_, head_dim_, n_head_, n_kv_,
                            attn_scale_, st_);
            return;
        }
        const int64_t total = pos + n;
        const int64_t cold = total - ring;
        const int stage_rows = kv_stage_rows();
        const size_t nvfp4_row = nvfp4_row_bytes();
        const size_t hq = (size_t) n_head_ * head_dim_;
        float* acc_ml = part_ml_;
        float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;

        const auto eval_piece = [&](const uint8_t* kp, const uint8_t* vp, int64_t r0, int m, bool first_piece) {
            const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
            const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
            const int n_causal = t1 - t0;
            const int n_full = n - t1;
            if (n_causal > 0) {
                const float* q_sub = q + (size_t) t0 * hq;
                float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
                float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
                q4_attend_nvfp4(q_sub, kp, vp, (pos + t0) - r0, n_causal, dst_out, score_, score_floats_,
                                head_dim_, n_head_, n_kv_, attn_scale_, st_, false, nullptr, 0, 0, dst_ml);
                if (!first_piece)
                    merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                     n_causal, n_head_, head_dim_, st_);
            }
            if (n_full > 0) {
                const float* q_sub = q + (size_t) t1 * hq;
                float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
                float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
                q4_attend_nvfp4(q_sub, kp, vp, (int64_t) m - n_full, n_full, dst_out, score_, score_floats_,
                                head_dim_, n_head_, n_kv_, attn_scale_, st_, true, nullptr, 0, 0, dst_ml);
                if (!first_piece)
                    merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                     n_full, n_head_, head_dim_, st_);
            }
        };

        const int m0 = (int) std::min<int64_t>(cold, stage_rows);
        const bool have_prefetch = prefetched_il_ == slot_idx && prefetched_m_ == m0 && m0 <= pos && !shared_ahead_;
        prefetched_il_ = -1;
        if (!have_prefetch) start_kv_stage_dma(B, 0, 0, m0, m0 > pos || shared_ahead_);
        for (int64_t c0 = 0, step = 0, step_idx = 0; c0 < cold; c0 += step, ++step_idx) {
            const int buf = (int) (step_idx & 1);
            step = std::min<int64_t>(cold - c0, stage_rows);
            if (c0 + step < cold) {
                const int64_t next_c0 = c0 + step;
                const int next_m = (int) std::min<int64_t>(cold - next_c0, stage_rows);
                start_kv_stage_dma(B, buf ^ 1, next_c0, next_m, next_c0 + next_m > pos || shared_ahead_);
            }
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[buf], 0), "wait kv stage");
            const KvStage& S = kv_stage_[buf];
            eval_piece(S.k_nvfp4, S.v_nvfp4, c0, (int) step, c0 == 0);
            ck(cudaEventRecord((cudaEvent_t) kv_use_ev_[buf], cs(st_)), "kv stage used");
        }

        const int p0 = (int) (cold % ring);
        const int m1 = ring - p0;
        const int m2 = p0;
        eval_piece(B.k_nvfp4 + (size_t) p0 * nvfp4_row, B.v_nvfp4 + (size_t) p0 * nvfp4_row, cold, m1, false);
        if (m2 > 0) eval_piece(B.k_nvfp4, B.v_nvfp4, cold + m1, m2, false);
        return;
    }
#endif
    const bool q8 = codes_read();
    const bool fd = fdec_ && pos >= fdec_from_;
    if (pos + n <= ring) {
        const Kvq8 kq8{B.k_codes, B.k_scales}, vq8{B.v_codes, B.v_scales};
        if (n >= kStageRows) {
            uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
            if (!(fattn_ && (q8 ? fattn_q8(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                           score_floats_, st_)
                                : fattn_f16(q, B.keys, B.vals, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_))))
                attend_batch(blas_, q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, score_floats_,
                             awork_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                             q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{}, kw, vw, q8 ? work_halves_ : 0);
        } else if (!(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                         score_, score_floats_, st_)
                               : fdec_f16(q, B.keys, B.vals, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_,
                                          attn_scale_, score_, score_floats_, st_)))) {
            attend(q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, chunk_, out, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, nullptr, 0, score_floats_,
                   q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{});
        }
        return;
    }

    const int64_t total = pos + n;
    const int64_t cold = total - ring;
    const int stage_rows = kv_stage_rows();
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t s_stride = kv_stride / 32;
    const size_t hq = (size_t) n_head_ * head_dim_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;

    const auto eval_piece = [&](const uint16_t* kc, const uint16_t* vc, Kvq8 kp, Kvq8 vp, int64_t r0, int m,
                                bool first_piece) {
        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (pos + t0) - r0, n_causal, false, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (int64_t) m - n_full, n_full, true, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    };

    const int m0 = (int) std::min<int64_t>(cold, stage_rows);
    const bool have_prefetch = prefetched_il_ == slot_idx && prefetched_m_ == m0 && m0 <= pos && !shared_ahead_;
    prefetched_il_ = -1;
    if (!have_prefetch) start_kv_stage_dma(B, 0, 0, m0, m0 > pos || shared_ahead_);
    for (int64_t c0 = 0, step = 0, step_idx = 0; c0 < cold; c0 += step, ++step_idx) {
        const int buf = (int) (step_idx & 1);
        step = std::min<int64_t>(cold - c0, stage_rows);
        if (c0 + step < cold) {
            const int64_t next_c0 = c0 + step;
            const int next_m = (int) std::min<int64_t>(cold - next_c0, stage_rows);
            start_kv_stage_dma(B, buf ^ 1, next_c0, next_m, next_c0 + next_m > pos || shared_ahead_);
        }
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[buf], 0), "wait kv stage");
        const KvStage& S = kv_stage_[buf];
        if (opt_.kv_format == KvFmt::kQ4_0) {
            dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, (int) step, st_);
            dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, (int) step, st_);
        }
        eval_piece(q8 ? nullptr : S.keys, q8 ? nullptr : S.vals, q8 ? Kvq8{S.k_codes, S.k_scales} : Kvq8{},
                   q8 ? Kvq8{S.v_codes, S.v_scales} : Kvq8{}, c0, (int) step, c0 == 0);
        ck(cudaEventRecord((cudaEvent_t) kv_use_ev_[buf], cs(st_)), "kv stage used");
    }

    const int p0 = (int) (cold % ring);
    const int m1 = ring - p0;
    const int m2 = p0;
    eval_piece(q8 ? nullptr : B.keys + (size_t) p0 * kv_stride, q8 ? nullptr : B.vals + (size_t) p0 * kv_stride,
               q8 ? Kvq8{B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * s_stride} : Kvq8{},
               q8 ? Kvq8{B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * s_stride} : Kvq8{},
               cold, m1, false);
    if (m2 > 0)
        eval_piece(q8 ? nullptr : B.keys, q8 ? nullptr : B.vals,
                   q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{},
                   cold + m1, m2, false);
}

// --kv-resident + QSA sparse: gather only the <= 2051 selected rows per token from pinned host RAM into kv_stage_[0].
void Qwen4::attn_stream_qsa(Block& B, CacheSlot& CS, int, int64_t pos, int n, const float* q, float* out,
                            const float* idx_q, const float* idx_pool) {
    const int ring = kv_ring();
    const bool q8 = codes_read();
    const int top_blocks = qsa_top_blocks(B.idx_block);
    const int max_blocks = (int) ((pos + n) / B.idx_block);
    const int q_chunk = std::max(1, std::min(n, (int) (score_floats_ / std::max(1, max_blocks))));
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t crow = kv_stride;
    const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t f16_row = kv_stride * sizeof(uint16_t);
    const float* iq_base = idx_q ? idx_q : idx_q_;
    const float* pool_base = idx_pool ? idx_pool : CS.idx_pool;

    for (int off = 0; off < n; off += q_chunk) {
        const int m = std::min(q_chunk, n - off);
        q4_qsa_score(iq_base + (size_t) off * (size_t) idx_heads_ * (size_t) idx_dim_, pool_base,
                     score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
        q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                    top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        // If all rows of this sub-batch still fit in VRAM ring without wrapping, attend directly from VRAM.
        if (pos + off + m <= ring) {
#if !defined(STRATA_GPU_METAL)
            if (nvfp4_kv()) {
                q4_qsa_attend_nvfp4(q + (size_t) off * hq, CS.k_nvfp4, CS.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_,
                                    qsa_sel_count_, out + (size_t) off * hq, score_, score_floats_, head_dim_,
                                    n_head_, n_kv_, m, attn_scale_, 0, st_);
                continue;
            }
#endif
            q4_qsa_attend(q + (size_t) off * hq, q8 ? nullptr : CS.keys, q8 ? nullptr : CS.vals,
                          q8 ? Kvq8{CS.k_codes, CS.k_scales} : Kvq8{}, q8 ? Kvq8{CS.v_codes, CS.v_scales} : Kvq8{},
                          qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, out + (size_t) off * hq,
                          score_, score_floats_, head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
            continue;
        }
        ck(cudaMemcpyAsync(h_sel_ids_, qsa_sel_ids_, (size_t) m * (size_t) qsa_sel_cap_ * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_ids d2h");
        ck(cudaMemcpyAsync(h_sel_count_, qsa_sel_count_, (size_t) m * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_count d2h");
        ck(cudaStreamSynchronize(cs(st_)), "qsa stream gather sync");
        KvStage& S = kv_stage_[0];
        for (int t = 0; t < m; ++t) {
            const int cnt = h_sel_count_[t];
            const int32_t* ids = h_sel_ids_ + (size_t) t * (size_t) qsa_sel_cap_;
#if !defined(STRATA_GPU_METAL)
            if (nvfp4_kv()) {
                const size_t nvfp4_row = nvfp4_row_bytes();
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * nvfp4_row, CS.h_k_nvfp4 + c * nvfp4_row, nvfp4_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * nvfp4_row, CS.h_v_nvfp4 + c * nvfp4_row, nvfp4_row);
                }
                ck(cudaMemcpyAsync(S.k_nvfp4, h_qsa_k_, (size_t) cnt * nvfp4_row, cudaMemcpyHostToDevice, cs(st_)),
                   "qsa k_nvfp4");
                ck(cudaMemcpyAsync(S.v_nvfp4, h_qsa_v_, (size_t) cnt * nvfp4_row, cudaMemcpyHostToDevice, cs(st_)),
                   "qsa v_nvfp4");
                q4_attend_nvfp4(q + (size_t) (off + t) * hq, S.k_nvfp4, S.v_nvfp4, cnt - 1, 1,
                                out + (size_t) (off + t) * hq, score_, score_floats_, head_dim_, n_head_, n_kv_,
                                attn_scale_, st_);
                ck(cudaStreamSynchronize(cs(st_)), "qsa token sync");
                continue;
            }
#endif
            if (opt_.kv_format == KvFmt::kQ4_0) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * q4_row, (const uint8_t*) CS.h_k_q4 + c * q4_row, q4_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * q4_row, (const uint8_t*) CS.h_v_q4 + c * q4_row, q4_row);
                }
                ck(cudaMemcpyAsync(S.k_q4, h_qsa_k_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k_q4");
                ck(cudaMemcpyAsync(S.v_q4, h_qsa_v_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v_q4");
                dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, cnt, st_);
                dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, cnt, st_);
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * crow, (const uint8_t*) CS.h_k_codes + c * crow, crow);
                    std::memcpy((uint8_t*) h_qsa_ks_ + (size_t) j * srow, (const uint8_t*) CS.h_k_scales + c * srow, srow);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * crow, (const uint8_t*) CS.h_v_codes + c * crow, crow);
                    std::memcpy((uint8_t*) h_qsa_vs_ + (size_t) j * srow, (const uint8_t*) CS.h_v_scales + c * srow, srow);
                }
                ck(cudaMemcpyAsync(S.k_codes, h_qsa_k_, (size_t) cnt * crow, cudaMemcpyHostToDevice, cs(st_)), "qsa kc");
                ck(cudaMemcpyAsync(S.k_scales, h_qsa_ks_, (size_t) cnt * srow, cudaMemcpyHostToDevice, cs(st_)), "qsa ks");
                ck(cudaMemcpyAsync(S.v_codes, h_qsa_v_, (size_t) cnt * crow, cudaMemcpyHostToDevice, cs(st_)), "qsa vc");
                ck(cudaMemcpyAsync(S.v_scales, h_qsa_vs_, (size_t) cnt * srow, cudaMemcpyHostToDevice, cs(st_)), "qsa vs");
            } else {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * f16_row, (const uint8_t*) CS.h_keys + c * f16_row, f16_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * f16_row, (const uint8_t*) CS.h_vals + c * f16_row, f16_row);
                }
                ck(cudaMemcpyAsync(S.keys, h_qsa_k_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k16");
                ck(cudaMemcpyAsync(S.vals, h_qsa_v_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v16");
            }
            // Attend over contiguous rows [0..cnt) using dense attend() for this 1 token!
            attend(q + (size_t) (off + t) * hq, q8 ? nullptr : S.keys, q8 ? nullptr : S.vals, cnt - 1, 1,
                   score_, 1, out + (size_t) (off + t) * hq, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                   0, 0, false, nullptr, 0, score_floats_,
                   q8 ? Kvq8{S.k_codes, S.k_scales} : Kvq8{}, q8 ? Kvq8{S.v_codes, S.v_scales} : Kvq8{});
            ck(cudaStreamSynchronize(cs(st_)), "qsa token sync");
        }
    }
}

void Qwen4::attn_run_stream(Block& B, CacheSlot& S, int slot_idx, int64_t pos, int n) {
    if (recording_) throw std::logic_error("a streamed attention layer is not recorded");
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    if (B.idx_block > 0) {
        lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        idx_store_pool(B, S, pos, n);
    }
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, nullptr);
    attn_store(B, S, pos, n);
    if (B.idx_block > 0 && pos + n > qsa_dense_limit(B.idx_block)) {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
        attn_stream_qsa(B, S, slot_idx, pos, n, q_, att_);
    } else {
        attn_stream_dense(S, slot_idx, pos, n, q_, att_);
    }
#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

int Qwen4::head_key(int il, int n) const {
    int base = 0;
    if (!blocks_[(size_t) il].gdn) {
        if (basinkv_on() && basinkv_) base = pos_ < basinkv_->resident_tokens() ? room_key(n) : 30;
        else base = room_key(n);
    }
    if (!loop_on()) return base;
    return pass_of(il) * 32 + base;
}

int Qwen4::tail_key(int il, int) const {
    if (!loop_on()) return 0;
    return pass_of(il);
}

void Qwen4::on_keep_truncate(int64_t new_pos, int, int) {
    if (!basinkv_) return;
    for (const CacheSlot& S : slots_) {
        if (S.il < n_layer_ && runs(S.il) && S.basin_layer >= 0)
            basinkv_->truncate_layer(S.basin_layer, (int32_t) new_pos, st_);
    }
}

void Qwen4::on_after_keep(int64_t new_pos) {
    if (!basinkv_ || !draft_ || (int) slots_.size() <= n_layer_) return;
    const int bl = slots_[(size_t) n_layer_].basin_layer;
    if (bl >= 0) basinkv_->truncate_layer(bl, (int32_t) new_pos, st_);
}

bool Qwen4::can_record(int n) const {
    if (!basinkv_on()) return true;
    return n == 1 && basinkv_ && basinkv_->is_using_uva();
}

void Qwen4::on_before_capture() {
    if (basinkv_) basinkv_->join_all_pending(st_);
}

void Qwen4::on_end_capture() {
    if (basinkv_) basinkv_->join_bg_in_capture(st_);
}

void Qwen4::on_graph_launch() {
    if (basinkv_) {
        basinkv_->join_all_pending(st_);
        basinkv_->mark_device_state_dirty();
    }
}

void Qwen4::attn_basinkv_exact(CacheSlot& S, int64_t pos, int n, const float* q, float* out) {
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const bool fd = fdec_ && pos >= fdec_from_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;
    const Kvq8 empty_q8{};

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        basinkv_->materialize_range_f16(S.basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (pos + t0) - r0, n_causal, false,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (int64_t) m - n_full, n_full, true,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    }
}

void Qwen4::attn_basinkv(Block& B, CacheSlot& S, int, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const bool graph_cap = recording_ && !direct_;
    const long long* at = graph_cap ? at_ : nullptr;
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);

    const int res = basinkv_->resident_tokens();
    uint16_t* hk = basinkv_->hot_k(S.basin_layer);
    uint16_t* hv = basinkv_->hot_v(S.basin_layer);

    if (graph_cap) {
        if (n != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
        attn_store(B, S, pos, 1);
        const long long* d_epos = basinkv_->d_eff_pos(S.basin_layer);
        const int eff_room = pos < res ? std::min({room(1), res, opt_.max_context}) : std::min(res, opt_.max_context);
        const int64_t bucket_pos = pos < res ? pos : (int64_t) res - 1;
        if (!(fdec_ && bucket_pos >= fdec_from_ &&
              fdec_f16(q_, hk, hv, pos, 1, d_epos, eff_room, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                       score_floats_, st_)))
            attend(q_, hk, hv, pos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   d_epos, eff_room, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
        basinkv_->submit_lookahead_graph_f32(S.basin_layer, q_, st_);
    } else if (n == 1) {
        attn_store(B, S, pos, 1);
        const int64_t epos = basinkv_->effective_pos(pos);
        if (!(fdec_ && epos >= fdec_from_ &&
              fdec_f16(q_, hk, hv, epos, 1, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                       score_floats_, st_)))
            attend(q_, hk, hv, epos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
        basinkv_->submit_lookahead_f32(S.basin_layer, q_, st_);
    } else if (pos + n <= res) {
        attn_store(B, S, pos, n);
        if (n >= kStageRows) {
            if (!(fattn_ && fattn_f16(q_, hk, hv, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                      score_floats_, st_)))
                attend_batch(blas_, q_, hk, hv, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                             attn_scale_, st_);
        } else if (!(fdec_ && pos >= fdec_from_ &&
                     fdec_f16(q_, hk, hv, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                              score_floats_, st_))) {
            attend(q_, hk, hv, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
        }
    } else if (n < kStageRows && (windowed_ || in_keep_replay_)) {
        // Long-context speculative decoding window / keep replay: compute K/V once, then step by contiguous
        // block segments so every token attends over the zero-hole sparse hot slab with exact causal ordering.
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_,
                       st_, nullptr, axes, sections_, nullptr);
        const int blk_sz = basinkv_->config().block_size;
        const size_t kv_stride = (size_t) n_kv_ * head_dim_;
        const size_t hq_stride = (size_t) n_head_ * head_dim_;
        for (int off = 0; off < n;) {
            const int64_t cur_pos = pos + off;
            const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
            const int seg_n = std::min(n - off, rem_in_blk);
            for (int t = 0; t < seg_n; ++t) {
                const size_t row_off = (size_t) (off + t) * kv_stride;
                basinkv_->append_decode_token_f32(S.basin_layer, k_ + row_off, v_ + row_off, (int32_t) (cur_pos + t),
                                                  st_);
            }
            const int64_t epos = basinkv_->effective_pos(cur_pos);
            const float* q_seg = q_ + (size_t) off * hq_stride;
            float* out_seg = att_ + (size_t) off * hq_stride;
            if (!(fdec_ && epos >= fdec_from_ &&
                  fdec_f16(q_seg, hk, hv, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_, attn_scale_,
                           score_, score_floats_, st_)))
                attend(q_seg, hk, hv, epos, seg_n, score_, chunk_, out_seg, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                       0, 0, false, nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
            off += seg_n;
        }
        const float* q_last = q_ + (size_t) (n - 1) * hq_stride;
        basinkv_->submit_lookahead_f32(S.basin_layer, q_last, st_);
    } else {
        // Long-context prefill chunk (including prompt tail 1 < n < kStageRows): exact chunked online softmax
        // over materialized host KV + prime sparse working set with the final prompt query for decode token 0.
        attn_store(B, S, pos, n);
        attn_basinkv_exact(S, pos, n, q_, att_);
        const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_ * (size_t) head_dim_;
        const int prime_cap = std::min(64, basinkv_->config().sparse_blocks);
        if (prime_cap > 0) basinkv_->submit_lookahead_f32(S.basin_layer, q_last, st_, prime_cap);
    }

#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn(Block& B, CacheSlot& S, int il, int64_t pos, int n) {
    const int slot_idx = (int) (&S - slots_.data());
    if (rows_of_) return attn_rows(B, S, il, n);
    if (basinkv_on()) return attn_basinkv(B, S, il, pos, n);
    if (kv_ring() > 0) return attn_run_stream(B, S, slot_idx, pos, n);

    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    const bool q8 = codes_read();

    const bool use_qsa = B.idx_block > 0 && (at ? (room(n) > idx_top_k_) : (pos + n > qsa_dense_limit(B.idx_block)));
    // Always update QSA indexer raw ring and pooled keys (even while pos+n <= 2051) so later long context has all pools!
#if defined(STRATA_GPU_METAL)
    if (B.idx_block > 0) {
        if (use_qsa) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        else lin(B.idx_k_proj, xn_, idx_kraw_, n);
    }
    lin(B.wq, xn_, qg_, n, xq_);
    if (B.idx_block > 0) idx_store_pool(B, S, pos, n);
    const bool qkv_proj_done = false;
#else
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    if (B.idx_block > 0) {
        const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
        float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
        if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
    }
    if (!qkv_proj_done) {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (B.idx_block > 0) {
        if (!idx_proj_done) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
        idx_store_pool(B, S, pos, n);
    }
    if (!qkv_proj_done) lin(B.wq, xn_, qg_, n, xq_);
#endif
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    attn_store(B, S, pos, n, qkv_proj_done);

    const Kvq8 kq8 = q8 ? Kvq8{S.k_codes, S.k_scales, kv_rs_} : Kvq8{};
    const Kvq8 vq8 = q8 ? Kvq8{S.v_codes, S.v_scales, kv_rs_} : Kvq8{};
    const uint16_t* kc = q8 ? nullptr : S.keys;
    const uint16_t* vc = q8 ? nullptr : S.vals;

    if (use_qsa) {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
        const int top_blocks = qsa_top_blocks(B.idx_block);
        const int max_blocks = at ? (room(n) / B.idx_block) : (int) ((pos + n) / B.idx_block);
        const size_t hq = (size_t) n_head_ * head_dim_;
        const size_t iq = (size_t) idx_heads_ * idx_dim_;
        const int q_chunk = at ? n : std::max(1, std::min(n, (int) (score_floats_ / std::max(1, max_blocks))));
        for (int off = 0; off < n; off += q_chunk) {
            const int m = std::min(q_chunk, n - off);
            q4_qsa_score(idx_q_ + (size_t) off * iq, S.idx_pool, score_, max_blocks, max_blocks,
                         idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos + off, m, st_, at);
#if !defined(STRATA_GPU_METAL)
            if (nvfp4_kv()) {
                q4_qsa_attend_nvfp4(q_ + (size_t) off * hq, S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_,
                                    qsa_sel_count_, att_ + (size_t) off * hq, score_, score_floats_, head_dim_,
                                    n_head_, n_kv_, m, attn_scale_, 0, st_);
            } else
#endif
            {
                q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                              att_ + (size_t) off * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                              attn_scale_, 0, st_);
            }
        }
#if !defined(STRATA_GPU_METAL)
    } else if (nvfp4_kv()) {
        if (n >= kStageRows) {
            if (!(fattn_ && fattn_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                        score_, score_floats_, st_)))
                q4_attend_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, att_, score_, score_floats_, head_dim_, n_head_,
                                n_kv_, attn_scale_, st_);
        } else {
            q4_attend_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, att_, score_, score_floats_, head_dim_, n_head_, n_kv_,
                            attn_scale_, st_, false, at, at ? room(n) : 0, 0, nullptr);
        }
#endif
    } else if (n >= kStageRows) {
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        if (!(fattn_ && (q8 ? fattn_q8(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                       score_floats_, st_)
                            : fattn_f16(q_, S.keys, S.vals, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                        score_, score_floats_, st_))))
            attend_batch(blas_, q_, kc, vc, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                         attn_scale_, st_, 0, 0, false, kq8, vq8, kw, vw, q8 ? work_halves_ : 0);
    } else if (!(fdec_ && pos >= fdec_from_ &&
                 (q8 ? fdec_q8(q_, kq8, vq8, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                               attn_scale_, score_, score_floats_, st_)
                     : fdec_f16(q_, S.keys, S.vals, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                                attn_scale_, score_, score_floats_, st_)))) {
        attend(q_, kc, vc, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_,
               0, 0, false, at, at ? room(n) : 0, 0, kq8, vq8, nullptr, score_floats_);
    }

#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn_rows(Block& B, CacheSlot& S, int, int n) {
    const int slot_idx = (int) (&S - slots_.data());
    const long long* at = at_;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const bool nv4 = nvfp4_kv();
    const bool codes = q8 || q4;
    const int ring = kv_ring();
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;
    const size_t iq = (size_t) idx_heads_ * idx_dim_;

    if (B.idx_block > 0) {
        lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        if (n <= Q4IdxSeqs::kMax) {
            Q4IdxSeqs iseq;
            for (int r = 0; r < n; ++r) {
                iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, S.idx_raw_ring);
                iseq.pool[r] = (float*) seq_buf(rows_of_[r].seq, S.idx_pool);
            }
            q4_idx_store_pool_seqs(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                   theta_scale_, sections_, n, rms_eps_, st_);
        } else {
            for (int i = 0, m; i < n; i += m) {
                const Row& r = rows_of_[i];
                m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
                q4_idx_store_pool(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                  (float*) seq_buf(r.seq, S.idx_raw_ring), (float*) seq_buf(r.seq, S.idx_pool),
                                  idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, 0, 0, m, rms_eps_, st_,
                                  at + 2 * i, nullptr);
            }
        }
    }

    lin(B.wq, xn_, qg_, n, xq_);
    lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);

    // Check if any sequence exceeds idx_top_k_ (requiring QSA sparse path).
    bool any_sparse = false;
    if (B.idx_block > 0) {
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
            if (sized > idx_top_k_) {
                any_sparse = true;
                break;
            }
        }
        if (any_sparse) {
#if !defined(STRATA_GPU_METAL)
            head_norm_rope_rows(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                                theta_scale_, n, rms_eps_, st_, sections_, at + 1);
#else
            for (int i = 0, m; i < n; i += m) {
                m = i + 1 < n && rows_of_[i + 1].seq == rows_of_[i].seq ? 2 : 1;
                head_norm_rope(idx_qraw_ + (size_t) i * iq, idx_dim_, fp(B.idx_q_norm), idx_q_ + (size_t) i * iq,
                               idx_dim_, idx_heads_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr,
                               sections_, at + 2 * i + 1);
            }
#endif
        }
    }

    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
        head_norm_rope(qg_ + 2 * (size_t) i * hq, 2 * head_dim_, fp(B.q_norm), q_ + (size_t) i * hq, head_dim_,
                       n_head_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        head_norm_rope(kraw_ + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_,
                       n_kv_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        if (ring > 0) {
            store_ring(S, r.pos, m, k_ + (size_t) i * kv, v_ + (size_t) i * kv);
            if (B.idx_block > 0 && r.pos + m > qsa_dense_limit(B.idx_block))
                attn_stream_qsa(B, S, slot_idx, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq,
                                idx_q_ + (size_t) i * iq, (const float*) seq_buf(r.seq, S.idx_pool));
            else
                attn_stream_dense(S, slot_idx, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq);
            continue;
        }
        Kvq8 kq{}, vq{};
        uint16_t *kc = nullptr, *vc = nullptr;
        uint8_t *knv4 = nullptr, *vnv4 = nullptr;
        if (nv4) {
#if !defined(STRATA_GPU_METAL)
            knv4 = (uint8_t*) seq_buf(r.seq, S.k_nvfp4);
            vnv4 = (uint8_t*) seq_buf(r.seq, S.v_nvfp4);
            q4_kv_store_nvfp4_at(k_ + (size_t) i * kv, v_ + (size_t) i * kv, knv4, vnv4, n_kv_, head_dim_, ai, m, 0,
                                 st_);
#endif
        } else if (q4) {
            kq = {(int8_t*) seq_buf(r.seq, S.k_codes), (uint16_t*) seq_buf(r.seq, S.k_scales), 0};
            vq = {(int8_t*) seq_buf(r.seq, S.v_codes), (uint16_t*) seq_buf(r.seq, S.v_scales), 0};
            block_q4_0* kb = (block_q4_0*) seq_buf(r.seq, S.k_q4);
            block_q4_0* vb = (block_q4_0*) seq_buf(r.seq, S.v_q4);
            store_q4_at(k_ + (size_t) i * kv, kb, (int) kv, ai, m, 0, st_);
            store_q4_at(v_ + (size_t) i * kv, vb, (int) kv, ai, m, 0, st_);
            dequant_q4_to_q8(kb, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, m, st_, ai);
            dequant_q4_to_q8(vb, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, m, st_, ai);
        } else if (q8) {
            kq = {(int8_t*) seq_buf(r.seq, S.k_codes), (uint16_t*) seq_buf(r.seq, S.k_scales), kv_rs_};
            vq = {(int8_t*) seq_buf(r.seq, S.v_codes), (uint16_t*) seq_buf(r.seq, S.v_scales), kv_rs_};
            store_q8_at(k_ + (size_t) i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
            store_q8_at(v_ + (size_t) i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
        } else {
            kc = (uint16_t*) seq_buf(r.seq, S.keys);
            vc = (uint16_t*) seq_buf(r.seq, S.vals);
            store_f16_at(k_ + (size_t) i * kv, kc, (int) kv, ai, m, 0, st_);
            store_f16_at(v_ + (size_t) i * kv, vc, (int) kv, ai, m, 0, st_);
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(m);
        pos_ = keep;
        if (B.idx_block > 0 && sized > idx_top_k_) {
            const int max_blocks = sized / B.idx_block;
            const float* pool = (const float*) seq_buf(r.seq, S.idx_pool);
            q4_qsa_score(idx_q_ + (size_t) i * iq, pool, score_, max_blocks, max_blocks,
                         idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        qsa_top_blocks(B.idx_block), B.idx_block, r.pos, m, st_, ai);
#if !defined(STRATA_GPU_METAL)
            if (nv4)
                q4_qsa_attend_nvfp4(q_ + (size_t) i * hq, knv4, vnv4, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                    att_ + (size_t) i * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                                    attn_scale_, 0, st_);
            else
#endif
                q4_qsa_attend(q_ + (size_t) i * hq, kc, vc, kq, vq, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                              att_ + (size_t) i * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                              attn_scale_, 0, st_);
#if !defined(STRATA_GPU_METAL)
        } else if (nv4) {
            q4_attend_nvfp4(q_ + (size_t) i * hq, knv4, vnv4, r.pos, m, att_ + (size_t) i * hq, score_, score_floats_,
                            head_dim_, n_head_, n_kv_, attn_scale_, st_, false, ai, sized, 0, nullptr);
#endif
        } else if (!(fdec_ && r.pos >= fdec_from_ &&
                     (codes ? fdec_q8(q_ + (size_t) i * hq, kq, vq, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                      head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)
                            : fdec_f16(q_ + (size_t) i * hq, kc, vc, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                       head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)))) {
            attend(q_ + (size_t) i * hq, kc, vc, r.pos, m, score_, chunk_, att_ + (size_t) i * hq, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, ai, sized, 0, kq, vq);
        }
    }
#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

// ---- Opt-in Looped Qwen4 Bridges & Layer Composition ----

int Qwen4::next_layer(int il) {
    if (loop_on() && il == loop_core_end_ - 1) {
        if (pass_ + 1 < loop_n_pass_) {
            ++pass_;
            return loop_core_start_;
        }
        pass_ = 0;
    }
    return il + 1;
}

void Qwen4::apply_loop_entry(int pass, int n) {
#if !defined(STRATA_GPU_METAL)
    const auto& PG = loop_dev_.passes[(size_t) (pass - 1)];
    q4_loop_entry_prep(loop_anchor_, loop_s_prev_, fp(loop_dev_.entry_norm_s), fp(loop_dev_.entry_norm_a),
                       loop_cat_, loop_stats_, n_embd_, hc_, n, rms_eps_, loop_s_hat_mul_ref_rms_, st_);
    lin(loop_dev_.entry_a, loop_cat_, loop_lo_, n);
    lin(loop_dev_.entry_b, loop_lo_, loop_delta_, n);
    q4_loop_entry_combine(loop_anchor_, loop_cat_, loop_delta_, loop_stats_,
                          fp(PG.gs_tanh), fp(PG.gm_eff), r_, n_embd_, hc_, n, rms_eps_, loop_delta_rms_match_, st_);
#else
    (void) pass;
    (void) n;
#endif
}

void Qwen4::apply_loop_mixer(int pass, int mi, const float* m_src, int n) {
#if !defined(STRATA_GPU_METAL)
    const auto& M = loop_dev_.mixers[(size_t) mi];
    const auto& MG = loop_dev_.passes[(size_t) (pass - 1)].mixer_gates[(size_t) mi];
    q4_gr_norm_quant(m_src, fp(M.norm), loop_cat_, nullptr, n_embd_, hc_, n, rms_eps_, st_);
    lin(M.mix_a, loop_cat_, loop_lo_, n);
    lin(M.mix_b, loop_lo_, loop_delta_, n);
    q4_loop_mixer_combine(r_, loop_delta_, fp(MG.one_plus_dkappa_eff), fp(MG.gamma_eff),
                          n_embd_, hc_, n, rms_eps_, loop_delta_rms_match_, st_);
#else
    (void) pass;
    (void) mi;
    (void) m_src;
    (void) n;
#endif
}

void Qwen4::layer_head(Layer& L, int il, int n) {
    if (il == lo_ && (!loop_on() || il != loop_core_start_ || pass_ == 0)) {
        if (il != loop_core_start_) pass_ = 0;
        gr_deferred_write_ = false;
    }
    Block& B = blocks_[(size_t) il];
    CacheSlot& S = active_slot(il);
    const bool deferred = gr_deferred_write_;
    gr_deferred_write_ = false;
    if (B.has_ple) {
        ple(B, n);
        dbg("ple", il, r_, hc_dim_);
    }
    if (loop_on()) {
        auto copy_hc = [&](const float* src, float* dst) {
            const size_t cnt = (size_t) n * (size_t) hc_dim_;
            if (n < kStageRows) copy2(src, dst, (int) cnt, nullptr, nullptr, 0, st_);
            else ck(cudaMemcpyAsync(dst, src, cnt * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "loop copy");
        };
        if (il == loop_core_start_) {
            if (pass_ == 0) copy_hc(r_, loop_anchor_);
            else apply_loop_entry(pass_, n);
            dbg("loop_in", il, r_, hc_dim_);
        }
        const int mi = loop_mixer_slot_[(size_t) il];
        if (mi >= 0) {
            if (!loop_mixer_core_exit_ && pass_ == 0) {
                copy_hc(r_, loop_taps_[(size_t) mi]);
            } else if (pass_ > 0) {
                if (!loop_mixer_core_exit_ && pass_ + 1 < loop_n_pass_) copy_hc(r_, loop_next_taps_[(size_t) mi]);
                const float* m_src = loop_mixer_core_exit_ ? loop_s_prev_ : loop_taps_[(size_t) mi];
                apply_loop_mixer(pass_, mi, m_src, n);
                dbg("loop_mix", il, r_, hc_dim_);
            }
        }
    }
    if (deferred) gr_read_after_write(B.hc_attn, r_, fo_, gr_inj_ffn_, xn_, xq_, gr_inj_attn_, n);
    else gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, n);
    dbg("attn_in", il, xn_, n_embd_);
    if (B.gdn) gdn(B, S, n);
    else attn(B, S, il, pos_, n);
    dbg("attn", il, ao_, n_embd_);
    gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, n);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

void Qwen4::layer_tail(Layer&, int il, int n) {
    bool tap_done = false;
    const bool allow_df2_tap = !loop_on() || il < loop_core_start_ || il >= loop_core_end_ || pass_ == loop_n_pass_ - 1;
#if defined(STRATA_GPU_METAL)
    // Inside a whole-pass recording, defer the FFN residual write into the next layer's hc_attn
    // gr_read_after_write (eliminating 1 kernel dispatch, 1 memory barrier, and 1 full r_ round-trip per layer).
    const bool can_defer = !loop_on() && whole_rec_ && !opt_.dump && il + 1 < hi_ && !blocks_[(size_t) (il + 1)].has_ple &&
                           !(df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size() &&
                             df2_tap_slot_[(size_t) il] >= 0);
    if (can_defer) {
        gr_deferred_write_ = true;
        return;
    }
    q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
#else
    if (std::exchange(moe_left_, false)) {
        float* tap_dst = nullptr;
        int64_t tap_stride = 0;
        const bool loop_cd_here =
            loop_on() && il == loop_core_end_ - 1 && pass_ + 1 >= loop_n_pass_ && loop_cd_omega_ != 0.f;
        if (allow_df2_tap && !loop_cd_here && df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0 && !in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
                const int nt = df2_->n_taps();
                tap_dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                tap_stride = (int64_t) nt * n_embd_;
                tap_done = true;
            }
        }
        q4_moe_combine_gr_write(r_, fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                tap_dst, tap_stride, n_embd_, n_used_, hc_, n, st_);
    } else {
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
    }
#endif
    dbg("l_last", il, r_, hc_dim_);
    if (loop_on() && il == loop_core_end_ - 1) {
        auto copy_hc = [&](const float* src, float* dst) {
            const size_t cnt = (size_t) n * (size_t) hc_dim_;
            if (n < kStageRows) copy2(src, dst, (int) cnt, nullptr, nullptr, 0, st_);
            else ck(cudaMemcpyAsync(dst, src, cnt * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "loop exit copy");
        };
        if (pass_ == 0) {
            copy_hc(r_, loop_s_prev_);
            if (loop_needs_s_ref()) copy_hc(r_, loop_s_ref_);
        } else if (pass_ + 1 < loop_n_pass_) {
            copy_hc(r_, loop_s_prev_);
            if (!loop_mixer_core_exit_) {
                for (size_t mi = 0; mi < loop_taps_.size(); ++mi) copy_hc(loop_next_taps_[mi], loop_taps_[mi]);
            }
        } else {
#if !defined(STRATA_GPU_METAL)
            if (loop_cd_omega_ != 0.f) {
                const float* s_ref = loop_cd_ref_first_ ? loop_s_ref_ : loop_s_prev_;
                q4_loop_cd_hidden(r_, s_ref, loop_cd_omega_, n_embd_, hc_, n, loop_cd_per_stream_, rms_eps_, st_);
                dbg("loop_cd", il, r_, hc_dim_);
            }
#endif
        }
    }
    if (!tap_done && allow_df2_tap && df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            if (!in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
                float* dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                DFlash2Drafter::tap_hc_mean(r_, dst, (int64_t) nt * n_embd_, n_embd_, hc_, n, st_);
            } else if (!recording_) {
                // Prompt prefill (read() or large eval()): write HC mean into dead gr_gate_, then D2H into pinned ring.
                DFlash2Drafter::tap_hc_mean(r_, gr_gate_, n_embd_, n_embd_, hc_, n, st_);
                const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
                const size_t spitch = (size_t) n_embd_ * sizeof(float);
                const int64_t p0 = pos_;
                int off = 0;
                while (off < n) {
                    const int rslot = (int) ((p0 + off) % kDf2Ring);
                    const int m = std::min(n - off, kDf2Ring - rslot);
                    float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                    const float* src = gr_gate_ + (size_t) off * (size_t) n_embd_;
                    ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
                       "df2 tap d2h");
                    off += m;
                }
                df2_ring_dirty_ = true;
            }
        }
    }
}

void Qwen4::flush_df2_pending() {
    if (!df2_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
    std::string err;
    if (!df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err))
        throw std::runtime_error("DFlash2 context flush failed: " + err);
    df2_pending_n_ = 0;
}

void Qwen4::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "df2 ring sync");
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
    while (cur < end) {
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (kDf2Ring - rslot)});
        ck(cudaMemcpy(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                      (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice),
           "df2 stage h2d");
        if (!df2_->context(d_df2_stage_, m, cur, err))
            throw std::runtime_error("DFlash2 prefill context failed: " + err);
        cur += m;
    }
    df2_ring_dirty_ = false;
}

void Qwen4::on_eval_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    if (df2_ring_dirty_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        upload_df2_ring(pos0, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
        df2_pending_pos0_ = pos0;
        df2_pending_n_ = n;
    }
}

void Qwen4::on_read_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    if (df2_pending_n_ > 0) flush_df2_pending();
    if (df2_ring_dirty_) upload_df2_ring(pos0, n);
}

void Qwen4::on_keep_replay(bool active) {
    in_keep_replay_ = active;
    if (!df2_) return;
    const size_t bytes =
        (size_t) DFlash2Drafter::kMaxRows * (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
    if (active) {
        df2_in_replay_ = true;
        ck(cudaMemcpyAsync(d_df2_backup_, df2_->landing(), bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 backup");
    } else {
        ck(cudaMemcpyAsync(df2_->landing(), d_df2_backup_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 restore");
        df2_in_replay_ = false;
    }
}

void Qwen4::on_keep(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
}

void Qwen4::on_reset() {
#if !defined(STRATA_GPU_METAL)
    ple_ahead_reset();   // a read given up, or the decode window's: nothing of it is the next request's
#endif
    if (df2_) {
        df2_->reset();
        df2_pending_pos0_ = 0;
        df2_pending_n_ = 0;
        df2_ring_dirty_ = false;
    }
    if (basinkv_) basinkv_->reset_all(st_);
}

void Qwen4::guess_block(int32_t token) {
    block_n_ = 0;
    if (!df2_) return;
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
            n_new = df2_pending_n_;
            pos0 = df2_pending_pos0_;
            taps = df2_->landing();
        }
        df2_pending_n_ = 0;
    }

    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft(taps, n_new, pos0, token, toks, probs, err))
        throw std::runtime_error("DFlash2 draft failed: " + err);
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
}

void Qwen4::output_rows(int first, int rows, float* h) {
    gr_read(out_hc_, r_ + (size_t) first * (size_t) hc_dim_, h, nullptr, nullptr, rows);
}

// ---- MoE Routing & Shared Expert (same math as Qwen3.5) ----

void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

void Qwen4::slots_moved() {
    if (!(opt_.cache_bias > 0.f)) return;
    const size_t ne = (size_t) n_expert_;
    std::vector<float> b(layers_.size() * ne, 0.f);
    if (b.empty()) return;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        const size_t nslot = std::min(ne, L.slot.size());
        for (size_t e = 0; e < nslot; ++e)
            if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
    }
    if (!cache_b_) cache_b_ = (float*) dmalloc(b.size() * sizeof(float), "scratch");
    h2d(cache_b_, b.data(), b.size() * sizeof(float));
    sync_st("cache bias");
}

bool Qwen4::route_card(int il, int n, int32_t* ids, float* w) {
    if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < kStageRows) {
        route_rows(rl_, n_expert_, n_used_, n, kGateSoftmaxLogitAdd, 1.f, cache_b_ + (size_t) il * n_expert_, nullptr,
                   true, 0.f, ids, w, st_);
        return true;
    }
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

bool Qwen4::fuse_sh_gate(const Layer& L, int il, int n) const {
#if defined(STRATA_GPU_METAL)
    (void) L;
    (void) il;
    (void) n;
    return false;
#else
    if (ahead_slots_ > 0 || n >= kStageRows || il < 0 || il >= (int) blocks_.size()) return false;
    const Dev& g = L.gate_inp;
    const Dev& s = blocks_[(size_t) il].sh_gate_inp;
    return g.p && s.p && g.type == s.type && (g.type == kTypeF32 || g.type == kTypeBF16) &&
           g.n_in == s.n_in && g.scale == 1.0f && s.scale == 1.0f;
#endif
}

void Qwen4::router_scores(const Layer& L, int n) {
    const int il = (int) (&L - layers_.data());
    if (fuse_sh_gate(L, il, n)) {
        lin_pair(L.gate_inp, blocks_[(size_t) il].sh_gate_inp, xn_, rl_, sg_, n, xq_);
        return;
    }
    Engine::router_scores(L, n);
}

void Qwen4::moe_shared(const Layer& L, int il, int n) {
#if !defined(STRATA_GPU_METAL)
    const Dev* ws[2] = {&L.sh_gate, &L.sh_up};
    float* ys[2] = {g_, u_};
    if (!lin_mixed(ws, ys, 2, n)) lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
    const bool q_down = L.sh_down.p && L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 &&
                        !(mmq_ && n >= kStageRows && Mmq::fits((int) L.sh_down.type, L.sh_down.n_out, L.sh_down.n_in)) &&
                        (n_ff_shexp_ % 32 == 0);
    if (q_down) {
        q4_swiglu_clamp_q8_1(g_, u_, q8_, n_ff_shexp_, n, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n, q8_);
    } else {
        swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n);
    }
    if (!fuse_sh_gate(L, il, n)) lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    if (!moe_sum_later(n)) mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
#else
    lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
    const bool q_down = (!std::isfinite(clamp_shexp_[(size_t) il]) || clamp_shexp_[(size_t) il] <= 0.f) &&
                        n < kStageRows && L.sh_down.p &&
                        L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 && (n_ff_shexp_ % 32 == 0);
    if (q_down) {
        kernels::native_swiglu_quantize_q8_1(g_, u_, q8_, n_ff_shexp_, n, st_);
        lin(L.sh_down, h_, fo_, n, q8_);
    } else {
        swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n);
    }
    q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
#endif
}

// ---- 4-Stream MTP Draft Block (blk.40) ----

void Qwen4::draft_input_q4(const int32_t* tokens, int64_t row, const float* h, int n, bool synced_metal) {
    const size_t e = (size_t) n_embd_;
#if defined(STRATA_GPU_METAL)
    float* direct_cur = (synced_metal && n < kStageRows) ? static_cast<float*>(gpu::host_view(cur_)) : nullptr;
#else
    (void) synced_metal;
    float* direct_cur = nullptr;
#endif
    if (direct_cur) {
        for (int t = 0; t < n; ++t) input(tokens[t], row + t, direct_cur + (size_t) t * e);
    } else {
        if (!ev_hr_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_hr_ = ev;
        } else {
            ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
        }
        const auto one = [&](int t) { input(tokens[t], row + t, h_r_ + (size_t) t * e); };
        if (n >= 64 && workers_) {
            for (int t = 0; t < n; ++t)
                if ((tokens[t] < 0 || tokens[t] >= n_vocab_) && !image_at(row + t))
                    throw std::runtime_error("a token id is outside the vocabulary");
            workers_->run(n, one);
        } else {
            for (int t = 0; t < n; ++t) one(t);
        }
        if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
        else ck(cudaMemcpyAsync(cur_, h_r_, (size_t) n * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    }

    // gr_xn_ is sized >= max(buf_rows_, 2) * hc_dim_, holding n * hc_ rows of 2*n_embd_ floats when n <= max(1, buf_rows_/2).
    // lin() enters the prompt MMQ path whenever rows >= kStageRows, which requires prompt/work buffers not to be lent
    // to the expert cache. When prompt_lent_ || work_lent_ (e.g. a prompt of < kStageRows tokens or keep() on an 8-16 GB
    // card), keep each lin() call strictly below kStageRows (chunked by <= 8, matching native_mmvq's 8-row tile).
    q4_mtp_eh_concat(cur_, h, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, n, rms_eps_, st_);
    const int total_s = n * hc_;
    if (total_s <= rows_ && !(prompt_lent_ || work_lent_)) {
        lin(d_proj_, gr_xn_, r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, kStageRows - 1, rows_}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            lin(d_proj_, gr_xn_ + (size_t) s * (size_t) (2 * n_embd_), r_ + (size_t) s * e, ms);
        }
    }
    gr_read(blocks_[(size_t) n_layer_].hc_attn, r_, xn_, xq_, gr_inj_attn_, n);
}

void Qwen4::block_attend(int64_t pos, int n) {
    attn(blocks_[(size_t) n_layer_], slots_[(size_t) n_layer_], n_layer_, pos, n);
}

void Qwen4::block_rows(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    CacheSlot& S = slots_[(size_t) n_layer_];
    if (B.idx_block > 0 && !basinkv_on()) {
        lin(B.idx_k_proj, xn_, idx_kraw_, n);
        idx_store_pool(B, S, pos, n);
    }
    attn_store(B, S, pos, n);
}

void Qwen4::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t dh = (size_t) hc_dim_;
    if (block_layer_ && first < n) {
        const int step_cap = std::max(1, std::min(buf_rows_ / 2, std::max(1, rows_ / hc_)));
        for (int at = first; at < n; at += step_cap) {
            const int m = std::min(step_cap, n - at);
            draft_input_q4(tokens + at, pos_ + at, hn_ + (size_t) at * dh, m);
            block_rows(pos_ + at, m);
        }
    }
    copy2(hn_ + (size_t) n * dh, hn_, hc_dim_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

void Qwen4::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + hc_dim_;
#if !defined(STRATA_GPU_METAL)
    ple_read_ahead(token, pos_ + i);   // the next window's rows of this token, read while the guesses are drafted
#endif
    draft_input_q4(&token, pos_ + i, i == 0 ? hn_ : own, 1, /*synced_metal=*/true);
    block_attend(pos_ + i, 1);
    gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, 1);
    moe_router(L, 1);
#if defined(STRATA_GPU_METAL)
    const bool draft_card = all_cached() && card_moe(1) && L.card != 0 &&
                            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                            kernels::native_mmvq_ids_supported((int) L.u_type) &&
                            kernels::native_mmvq_ids_supported((int) L.d_type);
#else
    const bool draft_card = false;
#endif
    if (!draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;
    if (!(draft_card && moe_card(L, n_layer_, 1))) {
        if (draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        if (moe(L, n_layer_, 1)) moe_add(1);
    }
    q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, 1, st_);
    // Save raw 4-stream residual for next chained draft step (i + 1)
    copy2(r_, own, hc_dim_, nullptr, nullptr, 0, st_);
    // Final MTP head collapses 4 streams via nextn.hc_head_* then projects via shared output.weight
    gr_read(d_hc_head_, r_, xn_, xq_, nullptr, 1);
    if (head2_) return;   // pick_guess() scores the rows from xn_
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (mtp_head_q4_) {
        q4_draft_head_gemv(mtp_head_q4_, xn_, mtp_head_q4_act_, logits_, n_embd_, mtp_head_rows_, 1, output_.scale, st_);
        finish_logits(logits_, 1);
        return;
    }
    if (mtp_head_sub_) {
        Dev head = output_;
        head.p = mtp_head_sub_;
        head.n_out = mtp_head_rows_;
        lin(head, xn_, logits_, 1, xq_);
        finish_logits(logits_, 1);
        return;
    }
#endif
    Dev head = output_;
    head.n_out = Engine::draft_rows();
    lin(head, xn_, logits_, 1, xq_);
    finish_logits(logits_, 1);
}

// ---- State & Cache Serialization (Conversations / Checkpoints) ----

void Qwen4::save_run(int il, int64_t pos, uint8_t* dst) { save_slots(il, pass_of(il), pos, dst); }

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) { save_slots(il, -1, pos, dst); }

void Qwen4::save_slots(int il, int pass, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.has_ple && B.ple_hist && pass <= 0) {
        const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
        ck(cudaMemcpyAsync(dst + (size_t) (B.ple_hist - state_) * sizeof(float), B.ple_hist, ple_n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save ple_hist");
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos >= s + 1) ? rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + state_n_ * sizeof(float) + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    const int p0 = pass < 0 ? 0 : pass;
    const int p1 = (pass < 0 && loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? loop_n_pass_ : (p0 + 1);
    for (int p = p0; p < p1; ++p) {
        const CacheSlot& S = slots_[(size_t) slot_of(il, p)];
        if (S.past) {
            const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
            ck(cudaMemcpyAsync(dst + (size_t) (S.past - state_) * sizeof(float), S.past, n * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)), "save gdn state");
        }
        if (!B.gdn && B.idx_block > 0 && S.idx_raw_ring) {
            uint8_t* edst = dst + state_n_ * sizeof(float) + S.extra_off;
            const size_t row_b = (size_t) idx_dim_ * sizeof(float);
            const int tail = (int) (pos % B.idx_block);
            std::memset(edst, 0, (size_t) (B.idx_block - 1) * row_b);
            for (int k = 0; k < tail; ++k) {
                const int64_t pt = pos - tail + k;
                const int slot = (int) (pt & (kIdxRawRing - 1));
                ck(cudaMemcpyAsync(edst + (size_t) k * row_b, S.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                                   cudaMemcpyDeviceToHost, cs(st_)), "save idx raw tail");
            }
        }
    }
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    if (has_ple_ && runs(ple_layer_)) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        std::memcpy(prev, src + ple_extra_off_, (size_t) n_prev * sizeof(int32_t));
        auto& rg = ple_ring_[(size_t) bound_];
        rg.fill(ple_eos_);
        for (int s = 0; s < n_prev; ++s)
            if (pos >= s + 1) rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] = prev[s];
    }
    bool copied = false;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!runs(S.il) || B.gdn || B.idx_block <= 0 || !S.idx_raw_ring) continue;
        const uint8_t* esrc = src + S.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos % B.idx_block);
        for (int k = 0; k < tail; ++k) {
            const int64_t p = pos - tail + k;
            const int slot = (int) (p & (kIdxRawRing - 1));
            h2d(S.idx_raw_ring + (size_t) slot * idx_dim_, esrc + (size_t) k * row_b, row_b);
            copied = true;
        }
    }
    if (copied) ck(cudaStreamSynchronize(cs(st_)), "load extra");
    if (df2_) {
        df2_->reset();
        df2_pending_pos0_ = 0;
        df2_pending_n_ = 0;
        df2_ring_dirty_ = false;
    }
    if (basinkv_) {
        basinkv_->truncate_all((int32_t) pos, st_);
        return;
    }
    sync_hot_ring(pos);
}

void Qwen4::sync_hot_ring(int64_t pos) {
    const int ring = kv_ring();
    if (ring <= 0) return;
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "sync_hot_ring kv_stream");
    prefetched_il_ = -1;
    if (pos <= 0) return;
    cover(pos);
    const int64_t hot_lo = std::max<int64_t>(0, pos - ring);
    const int kv_stride = n_kv_ * head_dim_;
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        for (const CacheSlot& B : slots_) {
            if (!B.k_nvfp4 || !B.h_k_nvfp4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy(B.k_nvfp4 + (size_t) p0 * row, B.h_k_nvfp4 + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring k_nvfp4");
                ck(cudaMemcpy(B.v_nvfp4 + (size_t) p0 * row, B.h_v_nvfp4 + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring v_nvfp4");
                r += m;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const int nb = kv_stride / 32;
        for (const CacheSlot& B : slots_) {
            if (!B.h_k_q4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                const int chunk = std::min(m, q4_stage_srows_);
                ck(cudaMemcpy(q4_stage_k_, (const uint8_t*) B.h_k_q4 + (size_t) r * q4_row,
                              (size_t) chunk * q4_row, cudaMemcpyHostToDevice), "sync_hot_ring k_q4");
                ck(cudaMemcpy(q4_stage_v_, (const uint8_t*) B.h_v_q4 + (size_t) r * q4_row,
                              (size_t) chunk * q4_row, cudaMemcpyHostToDevice), "sync_hot_ring v_q4");
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                r += chunk;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes || !B.h_k_codes) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.k_codes + (size_t) p0 * crow, (const uint8_t*) B.h_k_codes + (size_t) r * crow,
                              (size_t) m * crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.k_scales + (size_t) p0 * srow, (const uint8_t*) B.h_k_scales + (size_t) r * srow,
                              (size_t) m * srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_codes + (size_t) p0 * crow, (const uint8_t*) B.h_v_codes + (size_t) r * crow,
                              (size_t) m * crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_scales + (size_t) p0 * srow, (const uint8_t*) B.h_v_scales + (size_t) r * srow,
                              (size_t) m * srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (const CacheSlot& B : slots_) {
            if (!B.keys || !B.h_keys) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.keys + (size_t) p0 * row, (const uint8_t*) B.h_keys + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.vals + (size_t) p0 * row, (const uint8_t*) B.h_vals + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
        }
    }
}

size_t Qwen4::card_row_bytes() const {
    if (basinkv_on()) return (size_t) n_attn_slots_ * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    size_t kv_b = 0;
    if (nvfp4_kv())
        kv_b = (size_t) n_attn_slots_ * 2 * nvfp4_row_bytes();
    else if (opt_.kv_format == KvFmt::kQ4_0)
        kv_b = (size_t) n_attn_slots_ * 2 * (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    else if (opt_.kv_format == KvFmt::kQ8_0)
        kv_b = (size_t) n_attn_slots_ * 2 * ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv_b = (size_t) n_attn_slots_ * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    // One idx_pool slot per row that ends an idx_block (DeepSeek4 pattern).
    const size_t idx_b = (size_t) n_qsa_slots_ * (size_t) idx_dim_ * sizeof(float);
    return kv_b + idx_b;
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "save rows kv_stream");
    if (n == 0) return;

    if (basinkv_on()) {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (B.basin_layer < 0) continue;
            basinkv_->export_rows_f16(B.basin_layer, (int32_t) first, (int32_t) n,
                                      (uint16_t*) dst, (uint16_t*) (dst + bytes), st_);
            dst += 2 * bytes;
        }
        return;
    }

    const int ring = kv_ring();
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_nvfp4 && !B.h_k_nvfp4) continue;
            if (ring > 0) {
                std::memcpy(dst, B.h_k_nvfp4 + at, bytes); dst += bytes;
                std::memcpy(dst, B.h_v_nvfp4 + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, B.k_nvfp4 + at, bytes, cudaMemcpyDeviceToHost), "save rows k_nvfp4"); dst += bytes;
                ck(cudaMemcpy(dst, B.v_nvfp4 + at, bytes, cudaMemcpyDeviceToHost), "save rows v_nvfp4"); dst += bytes;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_k_q4 + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_v_q4 + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.k_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows k_q4"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.v_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows v_q4"); dst += bytes;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
        const size_t at_c = (size_t) first * pc, at_s = (size_t) first * ps;
        const auto save = [&](const void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy(dst, (const uint8_t*) cache + at, (size_t) n * width);
            else copy_rows_2d(dst, width, (const uint8_t*) cache + at, pitch, width, (size_t) n, cudaMemcpyDeviceToHost, "save rows");
            dst += (size_t) n * width;
        };
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            const bool h = ring > 0;
            save(h ? (const void*) B.h_k_codes : (const void*) B.k_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_k_scales : (const void*) B.k_scales, h, at_s, ps, srow);
            save(h ? (const void*) B.h_v_codes : (const void*) B.v_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_v_scales : (const void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_keys + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_vals + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.keys + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.vals + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
            }
        }
    }

    // Save QSA pooled indexer keys at the row index that completes each block.
    const size_t key_b = (size_t) idx_dim_ * sizeof(float);
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!S.idx_pool || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        std::memset(dst, 0, (size_t) n * key_b);
        if (b1 > b0) {
            copy_rows_2d(dst + (size_t) (b0 * r + r - 1 - first) * key_b, (size_t) r * key_b,
                         (const uint8_t*) S.idx_pool + (size_t) b0 * key_b, key_b, key_b, (size_t) (b1 - b0),
                         cudaMemcpyDeviceToHost, "save idx_pool");
        }
        dst += (size_t) n * key_b;
    }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "load rows kv_stream");
    prefetched_il_ = -1;
    if (n == 0) return;

    if (basinkv_on()) {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const CacheSlot& B : slots_) {
            if (B.basin_layer < 0) continue;
            const uint16_t* k_src = (const uint16_t*) (src + sk);
            const uint16_t* v_src = (const uint16_t*) (src + all + sk);
            basinkv_->import_rows_f16(B.basin_layer, k_src, v_src, (int32_t) first, (int32_t) n, st_);
            src += 2 * all;
        }
        return;
    }

    const int ring = kv_ring();
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_nvfp4 && !B.h_k_nvfp4) continue;
            if (ring > 0) {
                std::memcpy(B.h_k_nvfp4 + at, src + sk, bytes); src += all;
                std::memcpy(B.h_v_nvfp4 + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy(B.k_nvfp4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows k_nvfp4"); src += all;
                ck(cudaMemcpy(B.v_nvfp4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows v_nvfp4"); src += all;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int kv_stride = n_kv_ * head_dim_;
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        const size_t sk = (size_t) (first - from) * q4_row, all = (size_t) count * q4_row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_k_q4 + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_v_q4 + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.k_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows k_q4");
                dequant_q4_to_q8(B.k_q4 + (size_t) first * nb, B.k_codes + (size_t) first * kv_stride,
                                 B.k_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
                ck(cudaMemcpy((uint8_t*) B.v_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows v_q4");
                dequant_q4_to_q8(B.v_q4 + (size_t) first * nb, B.v_codes + (size_t) first * kv_stride,
                                 B.v_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
            }
        }
        if (ring == 0) ck(cudaStreamSynchronize(cs(st_)), "load rows q4 unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
        const size_t at_c = (size_t) first * pc, at_s = (size_t) first * ps;
        const auto load = [&](void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy((uint8_t*) cache + at, src + (size_t) (first - from) * width, (size_t) n * width);
            else copy_rows_2d((uint8_t*) cache + at, pitch, src + (size_t) (first - from) * width, width, width,
                              (size_t) n, cudaMemcpyHostToDevice, "load rows");
            src += (size_t) count * width;
        };
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            const bool h = ring > 0;
            load(h ? (void*) B.h_k_codes : (void*) B.k_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_k_scales : (void*) B.k_scales, h, at_s, ps, srow);
            load(h ? (void*) B.h_v_codes : (void*) B.v_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_v_scales : (void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const CacheSlot& B : slots_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_keys + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_vals + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.keys + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
                ck(cudaMemcpy((uint8_t*) B.vals + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
            }
        }
    }

    const size_t key_b = (size_t) idx_dim_ * sizeof(float);
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!S.idx_pool || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        if (b1 > b0) {
            copy_rows_2d((uint8_t*) S.idx_pool + (size_t) b0 * key_b, key_b,
                         src + (size_t) (b0 * r + r - 1 - from) * key_b, (size_t) r * key_b,
                         key_b, (size_t) (b1 - b0), cudaMemcpyHostToDevice, "load idx_pool");
        }
        src += (size_t) count * key_b;
    }
    if (ring > 0) sync_hot_ring(first + n);
}

}  // namespace strata::poly

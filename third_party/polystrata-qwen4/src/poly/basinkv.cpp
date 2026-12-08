// src/poly/basinkv.cpp - host-side configuration, partitioning, footprint estimation,
// WHT sign generation, and Metal/CPU stub lifecycle for BasinKV.
#include "basinkv.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::poly {

namespace {

constexpr int32_t kMaxSparseSlots = 2048;
constexpr int32_t kMaxTransferCap = 64;

uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

bool basinkv_wht_dim_supported(int32_t head_dim) noexcept {
    return head_dim == 64 || head_dim == 128 || head_dim == 192 ||
           head_dim == 256 || head_dim == 320 || head_dim == 512;
}

void basinkv_generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out) {
    out.resize(head_dim > 0 ? static_cast<size_t>(head_dim) : 0u);
    uint64_t st = seed;
    for (int32_t d = 0; d < head_dim; ++d) {
        const uint64_t r = splitmix64_next(st);
        out[static_cast<size_t>(d)] = (r & 1ULL) ? -1.0f : 1.0f;
    }
}

void basinkv_partition_window(int32_t resident_tokens, int32_t block_size,
                              int32_t& sink_blocks, int32_t& sparse_blocks, int32_t& local_blocks) {
    if (block_size <= 0) block_size = 16;
    if (resident_tokens < 256 || resident_tokens % 256 != 0)
        throw std::invalid_argument("--basinkv-resident must be a positive multiple of 256 (e.g. 2048, 4096)");
    const int32_t W = resident_tokens / block_size;
    if (W < 8)
        throw std::invalid_argument("--basinkv-resident is too small for block_size");
    if (W >= 24) {
        sink_blocks   = 4;
        local_blocks  = 12;
        sparse_blocks = W - sink_blocks - local_blocks;
    } else {
        // Compact window (e.g. 256 tokens -> W = 16 blocks at B = 16): 2 sink + 10 sparse + 4 local
        sink_blocks   = std::min<int32_t>(4, std::max<int32_t>(1, W / 8));
        local_blocks  = std::min<int32_t>(12, std::max<int32_t>(2, W / 4));
        sparse_blocks = W - sink_blocks - local_blocks;
    }
    if (sparse_blocks < 1 || sparse_blocks > kMaxSparseSlots)
        throw std::invalid_argument("--basinkv-resident yields unsupported sparse block count (1..2048)");
}

BasinIndexMode basinkv_parse_index_mode(const std::string& name) {
    if (name == "quest" || name == "quest_int8" || name == "int8") return BasinIndexMode::kQuestInt8;
    if (name == "sphere" || name == "sphere_int4") return BasinIndexMode::kSphereInt4;
    throw std::invalid_argument("--basinkv-index " + name + ": unknown mode (use quest or sphere)");
}

BasinHostQuant basinkv_parse_host_quant(const std::string& name) {
    if (name == "int8") return BasinHostQuant::kInt8;
    if (name == "wht_int4" || name == "wht4") return BasinHostQuant::kWhtInt4;
    throw std::invalid_argument("--basinkv-kv-quant " + name + ": unknown format (use int8 or wht_int4)");
}

const char* basinkv_index_mode_name(BasinIndexMode mode) noexcept {
    return mode == BasinIndexMode::kSphereInt4 ? "sphere" : "quest";
}

const char* basinkv_host_quant_name(BasinHostQuant mode) noexcept {
    return mode == BasinHostQuant::kWhtInt4 ? "wht_int4" : "int8";
}

void basinkv_validate_config(const BasinKvConfig& cfg) {
    if (cfg.n_layers < 1) throw std::invalid_argument("BasinKV: n_layers must be >= 1");
    if (cfg.n_head_kv < 1 || cfg.n_head_q < cfg.n_head_kv || (cfg.n_head_q % cfg.n_head_kv) != 0)
        throw std::invalid_argument("BasinKV: n_head_q must be a positive multiple of n_head_kv");
    if (cfg.head_dim < 16 || cfg.head_dim > 2048 || (cfg.head_dim % 4) != 0)
        throw std::invalid_argument("BasinKV: head_dim must be a multiple of 4 in [16, 2048]");
    if (cfg.block_size < 1 || cfg.block_size > 256)
        throw std::invalid_argument("BasinKV: block_size must be in [1, 256]");
    if (cfg.sink_blocks < 0)
        throw std::invalid_argument("BasinKV: sink_blocks must be >= 0");
    if (cfg.local_blocks < 2)
        throw std::invalid_argument("BasinKV: local_blocks must be >= 2 (at least 1 ring + 1 tail)");
    if (cfg.sparse_blocks < 0 || cfg.sparse_blocks > kMaxSparseSlots)
        throw std::invalid_argument("BasinKV: sparse_blocks must be in [0, 2048]");
    if (cfg.resident_blocks() < 3)
        throw std::invalid_argument("BasinKV: resident_blocks must be >= 3");
    if (cfg.max_seq_len < cfg.block_size)
        throw std::invalid_argument("BasinKV: max_seq_len must be >= block_size");
    if (cfg.transfer_cap < 1 || cfg.transfer_cap > kMaxTransferCap)
        throw std::invalid_argument("BasinKV: transfer_cap must be in [1, 64]");
    if (cfg.quest_alpha >= 0.0f && (!std::isfinite(cfg.quest_alpha) || cfg.quest_alpha > 1.0f))
        throw std::invalid_argument("BasinKV: quest_alpha must be in [0, 1] or negative (auto)");
    if (!std::isfinite(cfg.sphere_beta) || cfg.sphere_beta < 0.0f)
        throw std::invalid_argument("BasinKV: sphere_beta must be finite and >= 0");
    if ((cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) &&
        !basinkv_wht_dim_supported(cfg.head_dim)) {
        throw std::invalid_argument("BasinKV: SphereIndex / WHT-INT4 require head_dim in {64, 128, 192, 256, 320, 512}");
    }
}

BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg) noexcept {
    BasinKvFootprint fp;
    if (cfg.n_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim <= 0 || cfg.block_size <= 0 || cfg.max_seq_len <= 0)
        return fp;
    const size_t L  = static_cast<size_t>(cfg.n_layers);
    const size_t Hq = static_cast<size_t>(cfg.n_head_q);
    const size_t Hk = static_cast<size_t>(cfg.n_head_kv);
    const size_t D  = static_cast<size_t>(cfg.head_dim);
    const size_t B  = static_cast<size_t>(cfg.block_size);
    const size_t W  = static_cast<size_t>(cfg.resident_blocks());
    const size_t M  = static_cast<size_t>(cfg.max_blocks());
    const size_t C  = static_cast<size_t>(cfg.transfer_cap);
    const size_t plan_cap = std::max<size_t>(C, static_cast<size_t>(kMaxTransferCap));

    // FP16 hot slab: K and V, [W * B, H_kv, D] per layer
    fp.gpu_hot_kv_bytes = L * 2u * W * B * Hk * D * sizeof(uint16_t);

    // GPU block summary index
    if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
        fp.gpu_index_bytes = L * Hk * M * (D / 2u + sizeof(float) + 2u * sizeof(uint16_t)) + D * sizeof(float);
    } else {
        fp.gpu_index_bytes = L * Hk * M * (2u * D + 2u * sizeof(float)) + L * 2u * Hk * D * sizeof(float);
    }

    // Metadata: page tables, LRS, transfer plans, q_staging, scores scratch
    const size_t per_layer_meta =
        Hk * W * (sizeof(int32_t) + sizeof(int64_t)) +             // gpu_to_cpu + last_selected_step
        Hk * M * sizeof(int32_t) +                                 // cpu_to_gpu
        Hk * plan_cap * (2u * sizeof(int32_t) + sizeof(uint8_t)) + // src/dst/valid plan (sized for cap_override <= 64)
        Hq * D * sizeof(float) +                                   // q_staging
        64u;                                                       // device scalars
    const size_t shared_meta = Hk * M * sizeof(float);      // shared scores scratch
    fp.gpu_meta_bytes  = L * per_layer_meta + shared_meta;
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_meta_bytes;

    // Pinned host KV: [H_kv, M, B, host_kv_dim] + scales [H_kv, M, B] for both K and V
    const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
    fp.host_pinned_bytes = L * 2u * Hk * M * B * (hd + sizeof(float));
    return fp;
}

#if defined(STRATA_BASINKV_HOST_ONLY)
// Host-only stub for CPU-only unit tests (Metal uses engine/metal/src/poly/unported.cpp;
// CUDA and HIP link engine/src/poly/basinkv.cu).
struct BasinKvPool::Impl {
    BasinKvConfig cfg;
};

bool basinkv_gpu_available() noexcept { return false; }

BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() = default;

void BasinKvPool::init(const BasinKvConfig&) {
    throw std::runtime_error("BasinKV requires a CUDA or HIP build (not supported on Metal unified memory)");
}
void BasinKvPool::destroy() {}
bool BasinKvPool::is_initialized() const noexcept { return false; }
bool BasinKvPool::is_using_uva() const noexcept { return false; }
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept { return {}; }
void BasinKvPool::reset_all(void*) {}
void BasinKvPool::reset_layer(int32_t, void*) {}
void BasinKvPool::truncate_all(int32_t, void*) {}
void BasinKvPool::truncate_layer(int32_t, int32_t, void*) {}
uint16_t* BasinKvPool::hot_k(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_v(int32_t) const noexcept { return nullptr; }
const long long* BasinKvPool::d_eff_pos(int32_t) const noexcept { return nullptr; }
const int32_t* BasinKvPool::d_gpu_to_cpu(int32_t) const noexcept { return nullptr; }
int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept { return pos; }
int32_t BasinKvPool::seq_len(int32_t) const noexcept { return 0; }
int32_t BasinKvPool::resident_tokens() const noexcept { return 0; }
void BasinKvPool::wait_layer_ready(int32_t, void*) {}
void BasinKvPool::join_all_pending(void*) {}
void BasinKvPool::join_bg_in_capture(void*) {}
void BasinKvPool::mark_device_state_dirty() noexcept {}
void BasinKvPool::sync_host_state(void*) {}
void BasinKvPool::sync_background() {}
void BasinKvPool::append_prefill_chunk_f32(int32_t, const float*, const float*, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::materialize_range_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::append_decode_token_f32(int32_t, const float*, const float*, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::submit_lookahead_f32(int32_t, const float*, void*, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::append_decode_token_graph_f32(int32_t, const float*, const float*, const long long*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::submit_lookahead_graph_f32(int32_t, const float*, void*, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::export_rows_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::import_rows_f16(int32_t, const uint16_t*, const uint16_t*, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::score_layer_f32(int32_t, const float*, float*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::run_select_from_scores(int32_t, const float*, int32_t, int32_t, int64_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_page_tables(int32_t, std::vector<int32_t>&, std::vector<int32_t>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_quest_index(int32_t, std::vector<int8_t>&, std::vector<int8_t>&,
                                   std::vector<float>&, std::vector<float>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_sphere_index(int32_t, std::vector<uint8_t>&, std::vector<float>&,
                                    std::vector<uint16_t>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
uint64_t BasinKvPool::read_admitted_count(int32_t, void*) { return 0; }
#endif

}  // namespace strata::poly

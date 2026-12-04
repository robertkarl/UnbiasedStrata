// Per-layer n-gram embedding metadata shared by the layout checker and the native reader.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/ngram.hpp"

#include <iterator>
#include <limits>

namespace strata {

struct PleMetadata {
    int64_t layer = -1;
    int head_dim = 0;
    int64_t conv_kernel = 0;
    uint64_t min_rows = 0;
    kernels::PleConsts hash{};
};

inline std::string read_ple_metadata(const GgufFile& meta, const core::ModelGeometry& g, PleMetadata& ple) {
    using namespace kernels;
    ple = {};
    const auto* layers = meta.get("qwen4exp.ple.layers");
    if (!layers || (layers->type == MetaType::ARRAY && layers->count == 0)) return {};
    if (layers->type != MetaType::ARRAY || (layers->elem != MetaType::I32 && layers->elem != MetaType::U32) ||
        layers->count != 1 || layers->items[0].u >= (uint64_t) g.n_layers ||
        core::is_qsa_layer(g, (int64_t) layers->items[0].u))
        return "qwen4exp.ple.layers must identify one recurrent trunk layer";
    ple.layer = (int64_t) layers->items[0].u;

    auto scalar = [&](const char* key) -> int64_t {
        const auto* v = meta.get(key);
        return v && v->type == MetaType::U32 ? (int64_t) v->u : -1;
    };
    const int64_t width = scalar("qwen4exp.embedding_length_per_layer_input");
    if (width <= 0 || width > std::numeric_limits<int>::max() || width * PLE_N_HEADS != g.n_embd ||
        scalar("qwen4exp.ple.ngram_size") != NGRAM_SIZE || scalar("qwen4exp.ple.heads_per_ngram") != HEADS_PER_NGRAM)
        return "qwen4exp PLE dimensions do not describe a 16-head embedding-width gather";
    ple.head_dim = (int) width;
    ple.conv_kernel = scalar("qwen4exp.ple.conv_kernel");
    if (ple.conv_kernel <= 0) return "qwen4exp.ple.conv_kernel must be positive";
    const int64_t eos = scalar("qwen4exp.ple.eos_token_id");
    if (eos < 0 || eos >= g.n_vocab || eos > std::numeric_limits<int32_t>::max()) return "invalid qwen4exp.ple.eos_token_id";
    ple.hash.eos = (int32_t) eos;

    auto array = [&](const char* key, auto& dst) {
        const MetaValue* v = meta.get(key);
        if (!v || v->type != MetaType::ARRAY || v->elem != MetaType::U64 ||
            v->items.size() != std::size(dst) || v->count != std::size(dst)) return false;
        for (size_t i = 0; i < std::size(dst); ++i) dst[i] = v->items[i].u;
        return true;
    };
    if (!array("qwen4exp.ple.layer_multipliers", ple.hash.mult)) return "invalid qwen4exp.ple.layer_multipliers";
    if (!array("qwen4exp.ple.head_offsets", ple.hash.offset)) return "invalid qwen4exp.ple.head_offsets";
    if (!array("qwen4exp.ple.head_vocab_sizes", ple.hash.vocab)) return "invalid qwen4exp.ple.head_vocab_sizes";
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        const uint64_t start = ple.hash.offset[h], count = ple.hash.vocab[h];
        const uint64_t limit = std::numeric_limits<int32_t>::max(); // llama.cpp gathers with signed 32-bit row IDs
        if (!count || start > limit || count > limit - start)
            return "invalid PLE hash range for head " + std::to_string(h);
        ple.min_rows = std::max(ple.min_rows, start + count);
    }
    return {};
}

} // namespace strata

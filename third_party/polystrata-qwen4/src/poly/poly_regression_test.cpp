// src/poly/poly_regression_test.cpp - regression tests for strata-poly:
//   * #448: Gemma 4 loads and runs both WITH a gemma4-assistant --draft-model (no false nextn.eh_proj.weight
//     error) and WITHOUT --draft-model (no segfault), plus cross-TU ABI layout parity.
//   * #492 / #439: Inkling 2 Mini accepts default launch (batch=0 with --attn-requant q5_k --loop-bf16 --tail-skip 4),
//     --batch 1, --batch 15, and all supported --kv formats (fp16, q8_0, and fp8/q4_0 where ink_kv8_ok()), while
//     rejecting --batch 16 with the expected message.
//   * #483 / #418: route_rows() never emits sentinel expert id n_expert on degenerate all-NaN / all--inf rows.
//
// Builds tiny synthetic GGUF v3 files in a temporary directory and deletes them on exit; no model downloads needed.
// Exit 0: all checks passed; 77: no GPU device available.
#include "engine.hpp"
#include "runtime.hpp"
#include "fattn.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "sampler.hpp"
#include "inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;
namespace fs = std::filesystem;

int checks = 0;
int failed = 0;

void expect(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::fprintf(stderr, "FAIL: %s\n", what);
    } else {
        std::printf("PASS: %s\n", what);
    }
}

// Minimal GGUF v3 writer supporting UINT32, FLOAT32, STRING, UINT32-ARRAY metadata and F32/Q8_0 tensors.
class GgufBuilder {
public:
    static constexpr uint32_t kTypeF32 = 0;
    static constexpr uint32_t kTypeQ8_0 = 8;
    static constexpr uint32_t kTypeBF16 = 30;

    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b;
        put_u32(b, v);
        kv_.push_back({k, 4u, std::move(b)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b;
        put_f32(b, v);
        kv_.push_back({k, 6u, std::move(b)});
    }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b;
        put_str(b, v);
        kv_.push_back({k, 8u, std::move(b)});
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b;
        put_u32(b, 4u);
        put_u64(b, (uint64_t) v.size());
        for (uint32_t x : v) put_u32(b, x);
        kv_.push_back({k, 9u, std::move(b)});
    }

    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, float fill = 0.0f) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        std::vector<uint8_t> raw((size_t) elems * sizeof(float));
        for (uint64_t i = 0; i < elems; ++i) std::memcpy(raw.data() + i * 4, &fill, 4);
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }

    void add_f32_tensor_data(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }

    void add_bf16_tensor_data(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        for (size_t i = 0; i < vals.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &vals[i], 4);
            const uint16_t b = (uint16_t) (u >> 16);
            std::memcpy(raw.data() + i * 2, &b, 2);
        }
        tensors_.push_back({name, std::move(dims), kTypeBF16, std::move(raw)});
    }

    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t seed = 0) {
        if (seed == 0) {
            add_quant_tensor(name, kTypeQ8_0, 32, 34, std::move(dims));
            return;
        }
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t nblk = (size_t) (elems / 32);
        std::vector<uint8_t> raw(nblk * 34, 0);
        // Deterministic small non-zero Q8_0 blocks (fp16 scale ~0.002 = 0x1819, int8 codes in [-30, 30])
        uint32_t s = seed;
        const uint16_t sc_f16 = 0x1819u;  // ~0.001999 in IEEE FP16
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = raw.data() + b * 34;
            std::memcpy(blk, &sc_f16, 2);
            for (int j = 0; j < 32; ++j) {
                s = s * 1664525u + 1013904223u;
                blk[2 + j] = (uint8_t) (int8_t) ((int) ((s >> 24) % 61u) - 30);
            }
        }
        tensors_.push_back({name, std::move(dims), kTypeQ8_0, std::move(raw)});
    }

    void add_quant_tensor(const std::string& name, uint32_t ggml_type, uint64_t block_vals, size_t block_bytes,
                          std::vector<uint64_t> dims) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t bytes = (size_t) (elems / block_vals) * block_bytes;
        tensors_.push_back({name, std::move(dims), ggml_type, std::vector<uint8_t>(bytes, 0)});
    }

    void write(const fs::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_u32(hdr, 3u);
        put_u64(hdr, (uint64_t) tensors_.size());
        put_u64(hdr, (uint64_t) kv_.size());
        for (const auto& kv : kv_) {
            put_str(hdr, kv.key);
            put_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tensors_) {
            put_str(hdr, t.name);
            put_u32(hdr, (uint32_t) t.dims.size());
            for (uint64_t d : t.dims) put_u64(hdr, d);
            put_u32(hdr, t.type);
            put_u64(hdr, off);
            off += align32((uint64_t) t.data.size());
        }
        const size_t data_start = (size_t) align32((uint64_t) hdr.size());
        hdr.resize(data_start, 0);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write synthetic GGUF: " + path.string());
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            if (!t.data.empty())
                out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing synthetic GGUF: " + path.string());
    }

private:
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> val;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;

    static uint64_t align32(uint64_t x) { return (x + 31u) & ~uint64_t(31u); }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size();
        b.resize(p + 8);
        std::memcpy(b.data() + p, &v, 8);
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

void write_synthetic_gemma4(const fs::path& model_path, const fs::path& draft_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 64, kVocab = 64, kFf = 64, kFfExp = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kHead = 2, kKv = 1, kDim = 64, kWin = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "gemma4");
    m.add_u32("gemma4.block_count", kLayers);
    m.add_u32("gemma4.embedding_length", kEmbd);
    m.add_u32("gemma4.vocab_size", kVocab);
    m.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("gemma4.expert_count", kExp);
    m.add_u32("gemma4.expert_used_count", kUsed);
    m.add_u32("gemma4.expert_feed_forward_length", kFfExp);
    m.add_u32("gemma4.attention.sliding_window", kWin);
    m.add_u32("gemma4.attention.key_length", kDim);
    m.add_u32("gemma4.attention.value_length", kDim);
    m.add_u32("gemma4.attention.key_length_swa", kDim);
    m.add_u32("gemma4.attention.value_length_swa", kDim);
    m.add_f32("gemma4.rope.freq_base", 1000000.0f);
    m.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    m.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u});
    m.add_u32_arr("gemma4.attention.head_count", {kHead, kHead});
    m.add_u32_arr("gemma4.attention.head_count_kv", {kKv, kKv});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("rope_freqs.weight", {kDim / 2}, 1.0f);
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, kHead * kDim});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd});
        m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "post_attention_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_down.weight", {kFf, kEmbd});
        m.add_f32_tensor(p + "post_ffw_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.scale", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_1.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "pre_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    m.write(model_path);

    // Matching 1-layer gemma4-assistant draft GGUF (no blk.N.nextn.eh_proj.weight tensor!).
    GgufBuilder d;
    d.add_str("general.architecture", "gemma4-assistant");
    d.add_u32("gemma4-assistant.block_count", 1u);
    d.add_u32("gemma4-assistant.embedding_length", kEmbd);
    d.add_u32("gemma4-assistant.embedding_length_out", kEmbd);
    d.add_u32("gemma4-assistant.feed_forward_length", kFf);
    d.add_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6f);
    d.add_u32("gemma4-assistant.attention.sliding_window", kWin);
    d.add_u32("gemma4-assistant.attention.key_length", kDim);
    d.add_u32("gemma4-assistant.attention.key_length_swa", kDim);
    d.add_f32("gemma4-assistant.rope.freq_base", 1000000.0f);
    d.add_f32("gemma4-assistant.rope.freq_base_swa", 10000.0f);
    d.add_u32_arr("gemma4-assistant.attention.sliding_window_pattern", {1u});
    d.add_u32_arr("gemma4-assistant.attention.head_count", {kHead});
    d.add_u32_arr("gemma4-assistant.attention.head_count_kv", {kKv});

    d.add_q8_0_tensor("nextn.pre_projection.weight", {2 * kEmbd, kEmbd});
    d.add_q8_0_tensor("nextn.post_projection.weight", {kEmbd, kEmbd});
    d.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    d.add_f32_tensor("blk.0.attn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.attn_q.weight", {kEmbd, kHead * kDim});
    d.add_q8_0_tensor("blk.0.attn_output.weight", {kHead * kDim, kEmbd});
    d.add_f32_tensor("blk.0.attn_q_norm.weight", {kDim}, 1.0f);
    d.add_f32_tensor("blk.0.post_attention_norm.weight", {kEmbd}, 1.0f);
    d.add_f32_tensor("blk.0.ffn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.ffn_gate.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_up.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_down.weight", {kFf, kEmbd});
    d.add_f32_tensor("blk.0.post_ffw_norm.weight", {kEmbd}, 1.0f);
    d.write(draft_path);
}

void write_synthetic_inkling2(const fs::path& model_path, bool mixed_odd_quant = false) {
    constexpr uint32_t kLayers = 3, kEmbd = 256, kVocab = 64, kFfExp = 256;
    const uint32_t kExp = mixed_odd_quant ? 3u : 4u;
    constexpr uint32_t kUsed = 2, kHead = 2, kKv = 1, kDim = 128, kRel = 16;
    constexpr uint32_t kTaps = 4, kWin = 16, kRank = 32;
    const uint32_t swa[kLayers] = {1u, 1u, 0u};

    GgufBuilder m;
    m.add_str("general.architecture", "inkling2_loop");
    m.add_u32("inkling2_loop.block_count", kLayers);
    m.add_u32("inkling2_loop.embedding_length", kEmbd);
    m.add_u32("inkling2_loop.vocab_size", kVocab);
    m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("inkling2_loop.expert_count", kExp);
    m.add_u32("inkling2_loop.expert_used_count", kUsed);
    m.add_u32("inkling2_loop.expert_feed_forward_length", kFfExp);
    m.add_u32("inkling2_loop.attention.head_count", kHead);
    m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
    m.add_u32("inkling2_loop.attention.key_length", kDim);
    m.add_u32("inkling2_loop.attention.value_length", kDim);
    m.add_u32("inkling2_loop.attention.relative_length", kRel);
    m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
    m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
    m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
    m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
    m.add_u32("inkling2_loop.attention.sliding_window", kWin);
    m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
    m.add_u32("inkling2_loop.attn_res.block_size", 1u);
    m.add_f32("inkling2_loop.activation.situ_beta", 1.0f);
    m.add_f32("inkling2_loop.activation.situ_linear_beta", 0.0f);
    m.add_u32("inkling2_loop.loop.start", 1u);
    m.add_u32("inkling2_loop.loop.end", 2u);
    m.add_u32("inkling2_loop.loop.count", 2u);
    m.add_u32("inkling2_loop.loop.gate_rank", kRank);
    m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("token_embd_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("output_res_query.weight", {kEmbd}, 0.0f);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);

    const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hq = kHead * kDim;
        const uint32_t kv = kKv * kDim;
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_output.weight", {hq, kEmbd});
        m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_rel.weight", {kEmbd, kRel * kHead});
        m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kEmbd, kHead});
        m.add_f32_tensor(p + "attn_q_clip.weight", {kDim, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_bias.weight", {kRel, kWin}, 0.0f);
        m.add_f32_tensor(p + "attn_k_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_v_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        if (swa[il]) {
            m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        } else {
            m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kEmbd, kTaps * kKv});
            m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kEmbd, kTaps * kKv});
        }
        if (il > 0) m.add_f32_tensor(p + "attn_res_query.weight", {kEmbd, swa[il] ? 1u : 3u}, 0.0f);
        m.add_f32_tensor(p + "ffn_res_query.weight", {kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        if (il >= 1u && il < 2u) {
            m.add_f32_tensor(p + "loop_msg_query.weight", {kEmbd, 4u}, 0.0f);
            for (const char* cn : ctrl_names) {
                const std::string pre = p + "loop_" + cn + "_ctrl_";
                m.add_f32_tensor(pre + "down.weight", {2 * kEmbd, kRank}, 0.0f);
                m.add_f32_tensor(pre + "gain.weight", {kRank, kEmbd}, 0.0f);
                m.add_f32_tensor(pre + "forget.weight", {kRank, kEmbd}, 0.0f);
            }
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        if (mixed_odd_quant && il == 0) {
            // IQ2_S (type 22: 82 B/256) + IQ3_XXS (type 18: 98 B/256):
            // With 8-byte LCM (16072), slot_bytes = 80360 (%16 == 8); 3 odd slots shift Layer 1 (Q4_K) to 8 mod 16.
            // With 16-byte LCM (32144), slot_bytes = 96432 (%16 == 0) so every layer stays 16-byte aligned (#495, #507).
            m.add_quant_tensor(p + "ffn_gate_up_exps.weight", 22u, 256u, 82u, {kEmbd, 2 * kFfExp, kExp});
            m.add_quant_tensor(p + "ffn_down_exps.weight", 18u, 256u, 98u, {kFfExp, kEmbd, kExp});
        } else if (mixed_odd_quant) {
            // Q4_K (type 12: 144 B/256, RB%16==0): i8_mma.cuh uses 16-byte cp.async.cg.shared.global on mat base.
            m.add_quant_tensor(p + "ffn_gate_up_exps.weight", 12u, 256u, 144u, {kEmbd, 2 * kFfExp, kExp});
            m.add_quant_tensor(p + "ffn_down_exps.weight", 12u, 256u, 144u, {kFfExp, kEmbd, kExp});
        } else {
            m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
            m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
        }
    }
    m.write(model_path);
}

void write_synthetic_qwen4_nvfp4(const fs::path& model_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
    constexpr uint32_t kHead = 16, kKv = 2, kDim = 256, kRot = 64;
    constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
    constexpr uint32_t kIdxHeads = 4, kIdxDim = 64, kIdxTopK = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kLayers);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_u32("qwen4exp.rope.dimension_count", kRot);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.state_size", kSDim);
    m.add_u32("qwen4exp.ssm.group_count", kKHeads);
    m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen4exp.ssm.inner_size", kDInner);
    m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u});
    m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
    m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
    m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);

    uint32_t seed = 100;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
    m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
    m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
        m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
            m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
            m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
            m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
            m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }
    m.write(model_path);
}

void write_synthetic_qwen4_draft(const fs::path& model_path) {
    constexpr uint32_t kTrunk = 1, kNextn = 1, kAll = kTrunk + kNextn;
    constexpr uint32_t kEmbd = 256, kVocab = 512, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfShexp = 64;
    constexpr uint32_t kHead = 2, kKv = 1, kDim = 64;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kAll);
    m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfShexp);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.conv_kernel", 4u);
    m.add_u32("qwen4exp.ssm.state_size", 32u);
    m.add_u32("qwen4exp.ssm.group_count", 1u);
    m.add_u32("qwen4exp.ssm.time_step_rank", 1u);
    m.add_u32("qwen4exp.ssm.inner_size", 32u);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {0u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});

    // Non-zero constant-pattern token embeddings so hidden state entering output.weight is strictly non-zero and
    // aligned with planted rows 17 (strongest overall) and 411 (second strongest, in upper vocab).
    std::vector<float> emb((size_t) kVocab * kEmbd, 0.25f);
    m.add_f32_tensor_data("token_embd.weight", {kEmbd, kVocab}, emb);

    std::vector<float> out_w((size_t) kVocab * kEmbd, 0.0f);
    for (uint32_t i = 0; i < kEmbd; ++i) {
        out_w[(size_t) 17 * kEmbd + i] = 2.0f;    // global winner when full/prefix vocab is active
        out_w[(size_t) 411 * kEmbd + i] = 1.25f;  // high-ID winner when 17 is absent & curated vocab includes 411
        out_w[(size_t) 5 * kEmbd + i] = 0.40f;    // low-ID runner-up
    }
    m.add_f32_tensor_data("output.weight", {kEmbd, kVocab}, out_w);

    auto add_gr = [&](const std::string& prefix, bool need_inject) {
        m.add_f32_tensor(prefix + "_norm.weight", {kHcDim}, 1.0f);
        m.add_f32_tensor(prefix + "_down.weight", {kHcDim, kHcLr}, 0.0f);
        m.add_f32_tensor(prefix + "_up.weight", {kHcLr, kHcDim}, 0.0f);
        if (need_inject) m.add_f32_tensor(prefix + "_inject.weight", {kHcDim, kHc}, 0.0f);
    };
    add_gr("output_hc", false);

    for (uint32_t il = 0; il < kAll; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_gr(p + "hc_attn", true);
        add_gr(p + "hc_ffn", true);
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim});
        m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
        m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd});
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.0f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfShexp});
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp});
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd});
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    // Embedded MTP tensors on blk.1: identity-like projection from token embedding half so r_ carries positive signal
    const std::string mp = "blk." + std::to_string(kTrunk) + ".";
    std::vector<float> eh((size_t) kEmbd * (2u * kEmbd), 0.0f);
    for (uint32_t i = 0; i < kEmbd; ++i) eh[(size_t) i * (2u * kEmbd) + i] = 1.0f;
    m.add_f32_tensor_data(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, eh);
    m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
    add_gr(mp + "nextn.hc_head", false);
    m.write(model_path);
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old_val;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old_val = cur;
        }
        set(v);
    }
    ~ScopedEnv() {
        if (had) set(old_val.c_str());
        else unset();
    }
    void set(const char* v) {
#if defined(_WIN32)
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) setenv(key.c_str(), v, 1);
        else unsetenv(key.c_str());
#endif
    }
    void unset() {
#if defined(_WIN32)
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }
};

struct TempDir {
    fs::path path;
    TempDir() {
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            fs::path cand = base / ("poly_reg_test_" + std::to_string((unsigned long long) std::time(nullptr)) + "_" +
                                    std::to_string(attempt));
            std::error_code ec;
            if (fs::create_directories(cand, ec)) {
                path = cand;
                return;
            }
        }
        throw std::runtime_error("could not create temp directory");
    }
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) fs::remove_all(path, ec);
    }
};

}  // namespace

int main() {
    // 1. Cross-TU ABI layout parity & mismatch detection (#439, #448, #492).
    {
        Options o;
        expect(o.batch == 0 && o.kv_format == KvFmt::kFp16 && o.draft && !o.basinkv,
               "Options defaults: batch=0, kv=fp16, draft=true, basinkv=false");
        bool ok = true;
        try {
            check_options_abi(o, "poly_regression_test");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  unexpected ABI error: %s\n", e.what());
            ok = false;
        }
        expect(ok, "check_options_abi matches engine.cpp");

        // Simulate the exact +0x58 shifted layout seen in the corrupted v0.2.20-poly.10 incremental binary.
        PolyOptionsAbiLayout shifted = poly_options_abi_layout(o);
        shifted.batch_off -= 0x58;
        bool caught = false;
        try {
            verify_poly_options_abi<sizeof(Options), kPolyEngineAbiRev>(shifted, "stale_inkling2_sim");
        } catch (const std::logic_error& e) {
            caught = std::string(e.what()).find("ABI mismatch") != std::string::npos;
        }
        expect(caught, "verify_poly_options_abi rejects shifted Options offsets");
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("no GPU device; skipping GPU regression checks (%d host checks, %d failed)\n", checks, failed);
        return failed ? 1 : 77;
    }

    TempDir tmp;
    const fs::path gemma_path = tmp.path / "gemma4.gguf";
    const fs::path gemma_draft_path = tmp.path / "gemma4_assistant.gguf";
    const fs::path inkling_path = tmp.path / "inkling2.gguf";
    write_synthetic_gemma4(gemma_path, gemma_draft_path);
    write_synthetic_inkling2(inkling_path);

    // 2. #448: Gemma 4 WITH gemma4-assistant draft AND WITHOUT draft.
    {
        Options o;
        o.model = gemma_path.string();
        o.draft_model = gemma_draft_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            float prob = 0.f;
            const int32_t g = eng->draft(3, 0, &prob);
            ok = eng->drafts() && g >= 0 && g < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 + gemma4-assistant failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and drafts with gemma4-assistant (no nextn.eh_proj error)");
    }
    {
        Options o;
        o.model = gemma_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
            ok = !eng->drafts() && pick >= 0 && pick < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 no-draft failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and evaluates without --draft-model (no segfault)");
    }

    // 3. #492 / #439: Inkling 2 Mini default launch (no --batch), --batch 1, --batch 15, invalid --batch 16, and --kv.
    const bool fp8_supported = ink_kv8_ok();
    const KvFmt default_kv = fp8_supported ? KvFmt::kFp8 : KvFmt::kFp16;
    auto make_ink_opts = [&](int batch, KvFmt kv) {
        Options o;
        o.model = inkling_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        o.attn_requant = "q5_k";
        o.loop_bf16 = true;
        o.tail_skip = 4;
        o.batch = batch;
        o.kv_format = kv;
        return o;
    };

    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(0, default_kv));
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            ok = eng->sequences() == 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 default launch failed: %s\n", e.what());
        }
        expect(ok, "#492/#439: Inkling 2 default launch (batch=0, attn-requant=q5_k, loop-bf16, tail-skip=4) succeeds");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(1, default_kv));
            ok = eng->sequences() == 2;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 1 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 1 succeeds (sequences == 2)");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(15, KvFmt::kFp16));
            ok = eng->sequences() == 16;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 15 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 15 succeeds (sequences == 16)");
    }
    {
        bool rejected = false;
        try {
            (void) Engine::open(make_ink_opts(16, KvFmt::kFp16));
        } catch (const std::exception& e) {
            rejected = std::string(e.what()).find("Inkling 2 takes up to 15 sequences beside the first (--batch 1 to 15)") !=
                       std::string::npos;
            if (!rejected) std::fprintf(stderr, "  Inkling 2 --batch 16 unexpected error: %s\n", e.what());
        }
        expect(rejected, "#492: Inkling 2 --batch 16 is rejected with expected message");
    }
    {
        bool all_kv_ok = true;
        std::vector<KvFmt> fmts = {KvFmt::kFp16, KvFmt::kQ8_0};
        if (fp8_supported) {
            fmts.push_back(KvFmt::kFp8);
            fmts.push_back(KvFmt::kQ4_0);
        }
        for (KvFmt fmt : fmts) {
            try {
                auto eng = Engine::open(make_ink_opts(0, fmt));
                if (eng->kv_format() != (int) fmt) all_kv_ok = false;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling 2 --kv %d failed: %s\n", (int) fmt, e.what());
                all_kv_ok = false;
            }
        }
        expect(all_kv_ok, "#439: Inkling 2 accepts supported --kv formats (fp16, q8_0, and fp8/q4_0 on Ampere+)");
    }

    // 4. #483 / #418: route_rows() never emits sentinel n_expert=128 on all-NaN logits.
    {
        constexpr int kE = 128, kU = 8;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> lg(kE, qnan), bias(kE, 0.f);
        float *d_lg = nullptr, *d_b = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_lg, lg.size() * sizeof(float));
        cudaMalloc(&d_b, bias.size() * sizeof(float));
        cudaMalloc(&d_w, kU * sizeof(float));
        cudaMalloc(&d_ids, kU * sizeof(int32_t));
        cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);
        route_rows(d_lg, kE, kU, 1, 1, 1.f, d_b, nullptr, true, 8.f, d_ids, d_w, nullptr);
        std::vector<int32_t> ids(kU, -1);
        std::vector<float> w(kU, -1.f);
        cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_lg), cudaFree(d_b), cudaFree(d_w), cudaFree(d_ids);
        bool ok = cudaGetLastError() == cudaSuccess;
        std::vector<uint8_t> seen(kE, 0);
        for (int k = 0; k < kU; ++k) {
            const int id = ids[(size_t) k];
            ok = ok && id >= 0 && id < kE && !seen[(size_t) id] && w[(size_t) k] == 0.0f;
            if (id >= 0 && id < kE) seen[(size_t) id] = 1;
        }
        expect(ok, "#483/#418: route_rows on all-NaN Inkling 2 logits emits valid distinct ids with w=0, never sentinel n_expert");
    }

    // 5. #436: logit_bias parsing, Sampler::greedy() opt-out, hard exclusion (<= -100), soft bias, and penalty ordering.
    {
        std::vector<std::pair<int32_t, float>> lb;
        expect(parse_logit_bias("", lb) && lb.empty(), "#436: empty logit_bias parses cleanly");
        expect(parse_logit_bias("9419:-100,42:2.5,0:-3.25", lb) && lb.size() == 3 &&
                   lb[0].first == 9419 && lb[0].second == -100.f &&
                   lb[1].first == 42 && lb[1].second == 2.5f &&
                   lb[2].first == 0 && lb[2].second == -3.25f,
               "#436: valid logit_bias list parses exact (id, bias) pairs");
        expect(!parse_logit_bias("9419", lb) && !parse_logit_bias("-1:1.0", lb) &&
                   !parse_logit_bias("10:nan", lb) && !parse_logit_bias("10:1.0,", lb) &&
                   !parse_logit_bias("abc:1.0", lb),
               "#436: malformed logit_bias strings are rejected");

        Sampling s;
        expect(Sampler::greedy(s), "#436: Sampler::greedy() stays true when logit_bias is empty (zero overhead)");
        s.logit_bias = {{2, -100.f}};
        expect(!Sampler::greedy(s), "#436: Sampler::greedy() turns off card_picks when logit_bias is non-empty");

        Sampler sampler;
        std::mt19937_64 rng(7);
        const std::vector<float> logits = {1.0f, 3.0f, 5.0f, 2.0f};
        std::vector<float> orig = logits;
        const std::vector<int32_t> hist = {};

        // Unbiased greedy picks token 2 (logit 5.0)
        Sampling s0;
        expect(sampler.pick(logits.data(), 4, s0, hist, rng) == 2, "#436: unbiased greedy picks token 2");
        // Hard ban token 2 (-100 -> -INFINITY) picks token 1 (logit 3.0)
        expect(sampler.pick(logits.data(), 4, s, hist, rng) == 1, "#436: -100 hard exclusion bans token 2 -> picks 1");
        // Soft positive bias (+4.5 on token 0 -> 5.5 > 5.0) picks token 0, raw logits untouched
        Sampling s_pos;
        s_pos.logit_bias = {{0, 4.5f}};
        expect(sampler.pick(logits.data(), 4, s_pos, hist, rng) == 0 && logits == orig,
               "#436: positive bias boosts token 0 without mutating raw logits");
        // Temperature > 0 sampling respects -100 ban (never draws banned token across 64 draws)
        Sampling s_temp;
        s_temp.temperature = 1.0f;
        s_temp.top_k = 0;
        s_temp.logit_bias = {{2, -100.f}, {1, -100.f}};
        bool banned_drawn = false;
        for (int i = 0; i < 64; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_temp, hist, rng);
            if (tok == 1 || tok == 2) banned_drawn = true;
        }
        expect(!banned_drawn, "#436: temperature sampling never draws -100 excluded tokens");
        // Out-of-range token ID in logit_bias is safely ignored
        Sampling s_oob;
        s_oob.logit_bias = {{999999, -100.f}, {2, -3.5f}};
        expect(sampler.pick(logits.data(), 4, s_oob, hist, rng) == 1,
               "#436: out-of-range bias ID ignored and soft negative bias (-3.5) demotes token 2 below token 1");
        // All-banned top_k subset with temperature > 0 must fall back cleanly (no NaN/UB in softmax)
        Sampling s_all_ban;
        s_all_ban.temperature = 1.0f;
        s_all_ban.top_k = 2;
        s_all_ban.logit_bias = {{0, -100.f}, {1, -100.f}, {2, -100.f}, {3, -100.f}};
        bool valid_all_ban = true;
        for (int i = 0; i < 16; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_all_ban, hist, rng);
            if (tok < 0 || tok >= 4) valid_all_ban = false;
        }
        expect(valid_all_ban, "#436: all-banned softmax falls back cleanly without NaN/UB");
    }

    // 6. #507: Inkling 2 chunked online-softmax BasinKV prefill (ink_attend_chunk) exactness & end-to-end long prefill.
    {
        auto f32_to_f16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            const uint32_t sign = (u >> 16) & 0x8000u;
            const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x7FFFFFu;
            if (exp <= 0) return (uint16_t) sign;
            if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
            return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
        };
        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            const uint32_t mant = h & 0x3FFu;
            uint32_t u = sign;
            if (exp == 0) {
                if (mant != 0) {
                    float f = std::ldexp((float) mant, -24);
                    return (h & 0x8000u) ? -f : f;
                }
            } else if (exp == 31) {
                u |= 0x7F800000u | (mant << 13);
            } else {
                u |= ((exp + 112u) << 23) | (mant << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        // 6a. Multi-chunk ink_attend_chunk() against FP64 reference for both n=25 (Ampere+ tensor-core fast path)
        //     and n=7 (warp fallback path), with non-multiple total_kv=205, chunk_size=64, rel_bias, sink, and gate.
        auto check_chunked = [&](int n_rows, int64_t pos, float tol) -> bool {
            constexpr int kHead = 6, kKv = 2, kDim = 128, kRel = 16, kExt = 96, kChunk = 64;
            const int64_t total_kv = pos + n_rows;
            const float scale = 1.0f / std::sqrt((float) kDim);
            auto det = [](int64_t idx, float amp) -> float {
                const uint64_t h = (uint64_t) idx * 6364136223846793005ULL + 1442695040888963407ULL;
                return amp * ((float) ((int) ((h >> 33) & 0xFFFFu) - 32768) / 32768.0f);
            };
            std::vector<float> hq((size_t) n_rows * kHead * kDim);
            std::vector<float> hr((size_t) n_rows * kHead * kRel);
            std::vector<float> hsink((size_t) n_rows * kHead);
            std::vector<float> hgate((size_t) n_rows * kHead * kDim);
            std::vector<float> hrb((size_t) kExt * kRel);
            std::vector<uint16_t> hk((size_t) total_kv * kKv * kDim);
            std::vector<uint16_t> hv((size_t) total_kv * kKv * kDim);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = det((int64_t) i + 1, 0.8f);
            for (size_t i = 0; i < hr.size(); ++i) hr[i] = det((int64_t) i + 100001, 0.5f);
            for (size_t i = 0; i < hsink.size(); ++i) hsink[i] = det((int64_t) i + 200001, 1.5f);
            for (size_t i = 0; i < hgate.size(); ++i) hgate[i] = det((int64_t) i + 300001, 1.2f);
            for (size_t i = 0; i < hrb.size(); ++i) hrb[i] = det((int64_t) i + 400001, 0.4f);
            for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_f16(det((int64_t) i + 500001, 0.8f));
            for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_f16(det((int64_t) i + 900001, 0.8f));

            // FP64 reference matching Inkling 2 attention (with virtual score-0 sink term and output sigmoid gate).
            std::vector<float> ref(hq.size(), 0.0f);
            const int per = kHead / kKv;
            for (int t = 0; t < n_rows; ++t) {
                const int64_t own = pos + t;
                for (int h = 0; h < kHead; ++h) {
                    const int g = h / per;
                    const size_t th = (size_t) t * kHead + h;
                    std::vector<double> sc((size_t) own + 1, 0.0);
                    double mx = 0.0;   // virtual sink term has score 0
                    for (int64_t key = 0; key <= own; ++key) {
                        double dot = 0.0;
                        for (int d = 0; d < kDim; ++d)
                            dot += (double) hq[th * kDim + d] * (double) f16_to_f32(hk[((size_t) key * kKv + g) * kDim + d]);
                        dot *= (double) scale;
                        const int64_t dist = own - key;
                        if (dist < kExt) {
                            for (int q = 0; q < kRel; ++q)
                                dot += (double) hr[th * kRel + q] * (double) hrb[(size_t) dist * kRel + q];
                        }
                        dot -= (double) hsink[th];
                        sc[(size_t) key] = dot;
                        if (dot > mx) mx = dot;
                    }
                    double denom = std::exp(0.0 - mx);
                    std::vector<double> acc(kDim, 0.0);
                    for (int64_t key = 0; key <= own; ++key) {
                        const double w = std::exp(sc[(size_t) key] - mx);
                        denom += w;
                        for (int d = 0; d < kDim; ++d)
                            acc[(size_t) d] += w * (double) f16_to_f32(hv[((size_t) key * kKv + g) * kDim + d]);
                    }
                    for (int d = 0; d < kDim; ++d) {
                        const double sg = 1.0 / (1.0 + std::exp(-(double) hgate[th * kDim + d]));
                        ref[th * kDim + d] = (float) ((acc[(size_t) d] / denom) * sg);
                    }
                }
            }

            float *dq = nullptr, *dr = nullptr, *dsink = nullptr, *dgate = nullptr, *drb = nullptr;
            float *dout = nullptr, *dml = nullptr;
            uint16_t *dk = nullptr, *dv = nullptr;
            const size_t chunk_kv = (size_t) kChunk * kKv * kDim * sizeof(uint16_t);
            cudaMalloc(&dq, hq.size() * sizeof(float));
            cudaMalloc(&dr, hr.size() * sizeof(float));
            cudaMalloc(&dsink, hsink.size() * sizeof(float));
            cudaMalloc(&dgate, hgate.size() * sizeof(float));
            cudaMalloc(&drb, hrb.size() * sizeof(float));
            cudaMalloc(&dout, hq.size() * sizeof(float));
            cudaMalloc(&dml, 2 * (size_t) n_rows * kHead * sizeof(float));
            cudaMalloc(&dk, chunk_kv);
            cudaMalloc(&dv, chunk_kv);
            cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dr, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dsink, hsink.data(), hsink.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(drb, hrb.data(), hrb.size() * sizeof(float), cudaMemcpyHostToDevice);

            for (int64_t r0 = 0; r0 < total_kv; r0 += kChunk) {
                const int m = (int) std::min<int64_t>(total_kv - r0, kChunk);
                const size_t bytes = (size_t) m * kKv * kDim * sizeof(uint16_t);
                cudaMemcpy(dk, hk.data() + (size_t) r0 * kKv * kDim, bytes, cudaMemcpyHostToDevice);
                cudaMemcpy(dv, hv.data() + (size_t) r0 * kKv * kDim, bytes, cudaMemcpyHostToDevice);
                InkAttn a;
                a.q = dq;
                a.r = dr;
                a.sink = dsink;
                a.keys = dk;
                a.vals = dv;
                a.rel_bias = drb;
                a.gate = dgate;
                a.out = dout;
                a.pos = pos;
                a.rows = n_rows;
                a.n_head = kHead;
                a.n_kv = kKv;
                a.dim = kDim;
                a.n_rel = kRel;
                a.extent = kExt;
                a.scale = scale;
                a.chunk_ml = dml;
                a.chunk_start = r0;
                a.chunk_end = r0 + m;
                a.chunk_first = (r0 == 0);
                a.chunk_last = (r0 + m >= total_kv);
                ink_attend_chunk(a, nullptr);
            }
            std::vector<float> got(hq.size(), 0.0f);
            cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const cudaError_t cerr = cudaDeviceSynchronize();
            cudaFree(dq), cudaFree(dr), cudaFree(dsink), cudaFree(dgate), cudaFree(drb);
            cudaFree(dout), cudaFree(dml), cudaFree(dk), cudaFree(dv);
            if (cerr != cudaSuccess) return false;
            float max_err = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) return false;
                max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            }
            if (max_err > tol)
                std::fprintf(stderr, "  ink_attend_chunk(n=%d, pos=%lld) max_err=%g > tol=%g\n",
                             n_rows, (long long) pos, max_err, tol);
            return max_err <= tol;
        };
        expect(check_chunked(25, 180, 1e-2f),
               "#507: ink_attend_chunk (n=25 fast path, 4 chunks, tail=13) matches FP64 reference");
        expect(check_chunked(7, 198, 2e-3f),
               "#507: ink_attend_chunk (n=7 warp fallback, 4 chunks, tail=13) matches FP64 reference");

        // 6b. End-to-end synthetic Inkling 2 with --basinkv (wht_int4) crossing resident_tokens with both
        //     batch prefill (n=32), small-chunk long prefill (n=7 < kStageRows), and single-token decode.
        bool e2e_ok = false;
        try {
            Options o = make_ink_opts(0, KvFmt::kFp16);
            o.max_context = 512;
            o.prompt_batch = 32;
            o.basinkv = true;
            o.basinkv_resident = 256;
            o.basinkv_cap = 4;
            o.basinkv_kv_quant = "wht_int4";
            auto eng = Engine::open(o);
            std::vector<int32_t> prompt(260);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) (i % 64);
            // Cross resident=256 in 32-token batches (long_prefill batch path)
            for (size_t at = 0; at < prompt.size(); at += 32) {
                const int m = (int) std::min<size_t>(32, prompt.size() - at);
                eng->eval(prompt.data() + at, m, false);
            }
            // Small chunk (1 < n < kStageRows) past resident=256 (previously risked score_n_ overflow & mid-run shrink)
            const int32_t tail7[7] = {3, 5, 7, 11, 13, 17, 19};
            eng->eval(tail7, 7, false);
            // Single-token decode step
            const int32_t dec = 23;
            eng->eval(&dec, 1, true);
            const float* lg = eng->logits();
            bool finite = lg != nullptr;
            for (int v = 0; finite && v < eng->n_vocab(); ++v) finite = std::isfinite(lg[v]);
            e2e_ok = finite && cudaGetLastError() == cudaSuccess;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 BasinKV e2e failed: %s\n", e.what());
        }
        expect(e2e_ok, "#507: Inkling 2 --basinkv (wht_int4) survives batch + small-chunk long prefill + decode");
    }

    // 7. #495 / #507: Mixed-quant MoE expert slots (IQ2_S/IQ3_XXS -> Q4_K, odd 3 experts/layer) must stay 16-byte
    //    aligned in arena_ (so subsequent layers and mul_at / i8_mma.cuh RAW cp.async / gather_pieces stay 16B-aligned),
    //    and dense --kv q4_0 + resize_cache() + trim_kv() stay clean across prefill and decode.
    {
        const fs::path mixed_model = tmp.path / "inkling2-mixed-odd-align.gguf";
        write_synthetic_inkling2(mixed_model, /*mixed_odd_quant=*/true);
        bool align_ok = false;
        uint64_t exp_bytes_0 = 0, exp_bytes_1 = 0;
        try {
            Options o;
            o.model = mixed_model.string();
            o.max_context = 512;
            o.prompt_batch = 32;
            o.prompt_int8 = 1;
            o.kv_format = ink_kv8_ok() ? KvFmt::kQ4_0 : KvFmt::kFp16;
            o.draft = false;
            o.threads = 2;
            o.vram_reserve_mib = 0;
            auto eng = Engine::open(o);
            // double has 53-bit exact mantissa and 2^30 is an exact power of 2, so exp_at_ round-trips bit-exact here.
            exp_bytes_0 = (uint64_t) std::llround(eng->cached_gib() * double(1ull << 30));
            std::vector<int32_t> prompt(96);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) (i % 64);
            // Multi-batch prefill exercises moe_rows() -> i8_mma.cuh (Q4_K at Layer 1/2 after 3 odd IQ2_S/IQ3_XXS slots)
            for (size_t at = 0; at < prompt.size(); at += 32) {
                eng->eval(prompt.data() + at, 32, false);
            }
            const int32_t dec1 = 7;
            eng->eval(&dec1, 1, true);
            const float* lg1 = eng->logits();
            bool ok1 = lg1 != nullptr;
            for (int v = 0; ok1 && v < eng->n_vocab(); ++v) ok1 = std::isfinite(lg1[v]);
            // Exercise resize_cache() + trim_kv() + second batch prefill + decode
            eng->resize_cache(0);
            exp_bytes_1 = (uint64_t) std::llround(eng->cached_gib() * double(1ull << 30));
            eng->reset();
            (void) eng->trim_kv(32);
            eng->eval(prompt.data(), 32, false);
            const int32_t dec2 = 11;
            eng->eval(&dec2, 1, true);
            const float* lg2 = eng->logits();
            bool ok2 = lg2 != nullptr;
            for (int v = 0; ok2 && v < eng->n_vocab(); ++v) ok2 = std::isfinite(lg2[v]);
            align_ok = exp_bytes_0 > 0 && (exp_bytes_0 % 16) == 0 && exp_bytes_1 > 0 && (exp_bytes_1 % 16) == 0 &&
                       ok1 && ok2 && cudaGetLastError() == cudaSuccess;
            if (!align_ok)
                std::fprintf(stderr, "  exp_bytes_0=%llu (mod16=%llu) exp_bytes_1=%llu (mod16=%llu)\n",
                             (unsigned long long) exp_bytes_0, (unsigned long long) (exp_bytes_0 % 16),
                             (unsigned long long) exp_bytes_1, (unsigned long long) (exp_bytes_1 % 16));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #495/#507 mixed-quant odd-slot alignment test failed: %s\n", e.what());
        }
        expect(align_ok, "#495/#507: odd IQ2_S/IQ3_XXS slots + Q4_K i8_mma + dense kv_q4_0 + resize_cache stay 16B-aligned");
    }

    // 8. Qwen4 native NVFP4-G16 KV cache (--kv nvfp4): fail-fast checks, fattn_nvfp4 TC prefill parity vs FP64,
    //    and synthetic Qwen4 E2E (dense + QSA + multi-turn + CUDA graphs + --batch 2 + --kv-resident + snapshots).
    {
        const fs::path qwen4_path = tmp.path / "qwen4.gguf";
        write_synthetic_qwen4_nvfp4(qwen4_path);

        // Fail-fast: non-Qwen4 models must reject --kv nvfp4 clearly.
        for (const auto& [label, path] : std::vector<std::pair<const char*, fs::path>>{
                 {"Gemma 4", gemma_path}, {"Inkling 2", inkling_path}}) {
            Options o;
            o.model = path.string();
            o.max_context = 64;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--kv nvfp4") != std::string::npos &&
                           std::string(e.what()).find("Qwen4") != std::string::npos;
            }
            expect(rejected, (std::string("NVFP4 KV: non-Qwen4 model rejected cleanly (") + label + ")").c_str());
        }

        // Fail-fast: --basinkv combined with --kv nvfp4 must be rejected clearly.
        {
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 64;
            o.basinkv = true;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--basinkv") != std::string::npos;
            }
            expect(rejected, "NVFP4 KV: --basinkv + --kv nvfp4 rejected cleanly");
        }

        bool is_cuda_sm80 = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
            is_cuda_sm80 = true;
        }
#endif
        if (!is_cuda_sm80) {
            // Non-CUDA or pre-SM80 CUDA must also fail fast cleanly on Qwen4 --kv nvfp4.
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 64;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("SM80") != std::string::npos;
            }
            expect(rejected, "NVFP4 KV: non-SM80 / non-CUDA backend fails fast cleanly");
        } else {
            // 8a. fattn_nvfp4() SM80+ FP16 Tensor Core dense prefill parity vs FP64 across non-16-multiple lengths
            {
                constexpr int kDim = 256, kHeads = 16, kKv = 2, kG = kHeads / kKv, kTotal = 77;
                const size_t head_b = kv_nvfp4_bytes_per_head(kDim);
                const size_t row_b = kv_nvfp4_bytes_per_row(kKv, kDim);
                std::mt19937 rng(20261206);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> h_K((size_t) kTotal * kKv * kDim), h_V((size_t) kTotal * kKv * kDim);
                for (float& x : h_K) x = nd(rng);
                for (float& x : h_V) x = nd(rng);
                std::vector<uint8_t> h_knv((size_t) kTotal * row_b), h_vnv((size_t) kTotal * row_b);
                std::vector<float> deq_k(h_K.size()), deq_v(h_V.size());
                for (int t = 0; t < kTotal; ++t) {
                    for (int h = 0; h < kKv; ++h) {
                        const size_t fo = ((size_t) t * kKv + h) * kDim;
                        const size_t bo = ((size_t) t * kKv + h) * head_b;
                        kv_nvfp4_quantize_head_host(h_K.data() + fo, kDim, h_knv.data() + bo);
                        kv_nvfp4_quantize_head_host(h_V.data() + fo, kDim, h_vnv.data() + bo);
                        kv_nvfp4_dequantize_head_host(h_knv.data() + bo, kDim, deq_k.data() + fo);
                        kv_nvfp4_dequantize_head_host(h_vnv.data() + bo, kDim, deq_v.data() + fo);
                    }
                }
                uint8_t *d_k = nullptr, *d_v = nullptr;
                float *d_scratch = nullptr;
                const size_t scr_f = size_t(4) << 20;
                cudaMalloc(&d_k, h_knv.size());
                cudaMalloc(&d_v, h_vnv.size());
                cudaMalloc(&d_scratch, scr_f * sizeof(float));
                cudaMemcpy(d_k, h_knv.data(), h_knv.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_v, h_vnv.data(), h_vnv.size(), cudaMemcpyHostToDevice);

                const float scale = 1.0f / std::sqrt((float) kDim);
                const std::pair<int, int> spans[3] = {{0, 19}, {19, 23}, {42, 35}};  // multi-turn non-16-multiple
                bool fattn_ok = true;
                for (auto [p0, n] : spans) {
                    std::vector<float> h_Q((size_t) n * kHeads * kDim);
                    for (float& x : h_Q) x = nd(rng) * 0.5f;
                    float *d_q = nullptr, *d_out = nullptr;
                    cudaMalloc(&d_q, h_Q.size() * 4);
                    cudaMalloc(&d_out, h_Q.size() * 4);
                    cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemset(d_out, 0, h_Q.size() * 4);
                    const bool ran = fattn_nvfp4(d_q, d_k, d_v, p0, n, d_out, kDim, kHeads, kKv, scale,
                                                 d_scratch, scr_f, nullptr);
                    cudaDeviceSynchronize();
                    std::vector<float> got(h_Q.size());
                    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
                    cudaFree(d_q);
                    cudaFree(d_out);
                    if (!ran) { fattn_ok = false; break; }
                    double md = 0.0, max_ref = 1.0;
                    for (int qi = 0; qi < n; ++qi) {
                        const int nv = p0 + qi + 1;
                        for (int h = 0; h < kHeads; ++h) {
                            const int kvh = h / kG;
                            std::vector<double> sc((size_t) nv);
                            double mx = -1e300;
                            for (int c = 0; c < nv; ++c) {
                                double dot = 0.0;
                                for (int d = 0; d < kDim; ++d)
                                    dot += (double) h_Q[((size_t) qi * kHeads + h) * kDim + d] *
                                           (double) deq_k[((size_t) c * kKv + kvh) * kDim + d];
                                sc[(size_t) c] = dot * (double) scale;
                                mx = std::max(mx, sc[(size_t) c]);
                            }
                            double ls = 0.0;
                            for (int c = 0; c < nv; ++c) { sc[(size_t) c] = std::exp(sc[(size_t) c] - mx); ls += sc[(size_t) c]; }
                            for (int d = 0; d < kDim; ++d) {
                                double acc = 0.0;
                                for (int c = 0; c < nv; ++c)
                                    acc += sc[(size_t) c] * (double) deq_v[((size_t) c * kKv + kvh) * kDim + d];
                                const double r = acc / ls;
                                max_ref = std::max(max_ref, std::fabs(r));
                                md = std::max(md, std::fabs((double) got[((size_t) qi * kHeads + h) * kDim + d] - r));
                            }
                        }
                    }
                    if (md > 7.5e-3 * max_ref || !std::isfinite(md)) {
                        std::fprintf(stderr, "  fattn_nvfp4 pos=%d n=%d md=%.3e max_ref=%.3e\n", p0, n, md, max_ref);
                        fattn_ok = false;
                    }
                }
                cudaFree(d_k); cudaFree(d_v); cudaFree(d_scratch);
                expect(fattn_ok, "NVFP4 KV: fattn_nvfp4 SM80+ FP16 TC prefill matches FP64 (multi-turn non-16 lengths)");
            }

            // 8b. Synthetic Qwen4 E2E with --kv nvfp4 (dense + QSA + multi-turn + CUDA graphs + snapshot + --batch + --kv-resident)
            {
                auto make_q4_opts = [&](KvFmt fmt, int batch = 0, int resident = 0, bool graphs = true) {
                    Options o;
                    o.model = qwen4_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 64;
                    o.graphs = graphs;
                    o.kv_grow = (resident == 0);
                    o.kv_resident = resident;
                    o.batch = batch;
                    o.kv_format = fmt;
                    return o;
                };
                std::vector<int32_t> prompt(23);
                for (int i = 0; i < 23; ++i) prompt[(size_t) i] = (i * 7 + 3) % 64;
                std::vector<int32_t> turn2(11);
                for (int i = 0; i < 11; ++i) turn2[(size_t) i] = (i * 5 + 11) % 64;
                const int32_t dec_toks[3] = {17, 29, 41};

                // Single sequence: prefill (23 -> QSA), multi-turn continuation (11), 3x single-token decode (graphs on)
                std::vector<float> logits_nvfp4_end;
                bool single_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 0, 0, true));
                    // 1 QSA attention layer: 576 B KV + 64*4 B idx_pool = 832 B/row
                    const bool row_ok = eng->kv_format() == (int) KvFmt::kNvfp4 && eng->row_bytes() == (576 + 256);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    // Save snapshot at pos 23 before turn 2
                    std::vector<uint8_t> snap_rows((size_t) 23 * eng->row_bytes());
                    std::vector<uint8_t> snap_state(eng->state_bytes());
                    eng->save_rows(0, 23, snap_rows.data());
                    eng->save_state(snap_state.data());

                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    logits_nvfp4_end.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    bool finite = !logits_nvfp4_end.empty();
                    for (float v : logits_nvfp4_end) finite = finite && std::isfinite(v);

                    // Restore snapshot at pos 23 and replay turn 2 + dec_toks -> exact match!
                    eng->reset();
                    eng->load_rows(snap_rows.data(), 0, 23, 0, 23);
                    eng->load_state(snap_state.data(), 23);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    double snap_md = 0.0;
                    for (int v = 0; v < eng->n_vocab(); ++v)
                        snap_md = std::max(snap_md, std::fabs((double) eng->logits()[v] - (double) logits_nvfp4_end[(size_t) v]));
                    single_ok = row_ok && finite && snap_md < 1e-4;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 single/snapshot failed: %s\n", e.what());
                }
                expect(single_ok, "NVFP4 KV: Qwen4 E2E (576 B/cell, dense+QSA, multi-turn, CUDA graphs, snapshot restore)");

                // --batch 2 multi-sequence decode with --kv nvfp4
                bool batch_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 2, 0, false));
                    eng->bind(0);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    eng->bind(1);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) {
                        const int seqs[2] = {0, 1};
                        const int32_t toks[2] = {tok, tok};
                        eng->step(seqs, toks, 2);
                    }
                    double md = 0.0;
                    const float* l0 = eng->logits_of(0);
                    const float* l1 = eng->logits_of(1);
                    for (int v = 0; v < eng->n_vocab(); ++v) {
                        md = std::max(md, std::fabs((double) l0[v] - (double) logits_nvfp4_end[(size_t) v]));
                        md = std::max(md, std::fabs((double) l1[v] - (double) logits_nvfp4_end[(size_t) v]));
                    }
                    batch_ok = eng->sequences() == 3 && std::isfinite(md) && md < 1e-3;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 --batch 2 failed: %s\n", e.what());
                }
                expect(batch_ok, "NVFP4 KV: Qwen4 --batch 2 multi-sequence matches single-sequence logits");

                // --kv-resident 24 streaming across ring wraparound (23 + 11 + 3 = 37 > 24)
                bool stream_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 0, 24, false));
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    double md = 0.0;
                    for (int v = 0; v < eng->n_vocab(); ++v)
                        md = std::max(md, std::fabs((double) eng->logits()[v] - (double) logits_nvfp4_end[(size_t) v]));
                    stream_ok = std::isfinite(md) && md < 1e-3;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 --kv-resident 24 failed: %s\n", e.what());
                }
                expect(stream_ok, "NVFP4 KV: Qwen4 --kv-resident 24 ring streaming matches resident logits");

                // Default-off (--kv fp16) path remains deterministic and unaffected
                bool fp16_ok = false;
                try {
                    auto e1 = Engine::open(make_q4_opts(KvFmt::kFp16, 0, 0, true));
                    e1->eval(prompt.data(), (int) prompt.size(), true);
                    e1->eval(dec_toks, 1, true);
                    std::vector<float> a(e1->logits(), e1->logits() + e1->n_vocab());
                    auto e2 = Engine::open(make_q4_opts(KvFmt::kFp16, 0, 0, true));
                    e2->eval(prompt.data(), (int) prompt.size(), true);
                    e2->eval(dec_toks, 1, true);
                    std::vector<float> b(e2->logits(), e2->logits() + e2->n_vocab());
                    fp16_ok = (a == b) && !a.empty() && std::isfinite(a[0]);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 default FP16 check failed: %s\n", e.what());
                }
                expect(fp16_ok, "NVFP4 KV: default-off (--kv fp16) path stays bit-exact deterministic");
            }
        }
    }

    // 9. Poly.12 Qwen4 curated draft vocab + 4-bit (Q4_0) draft head: default-OFF bit-exactness, high-ID remapping,
    //    target-head losslessness, and illegal parameter combination fast-fail checks.
    {
        const fs::path q4_path = tmp.path / "qwen4_synth.gguf";
        write_synthetic_qwen4_draft(q4_path);
        const fs::path vocab_cur = tmp.path / "curated_q4.bin";
        const fs::path vocab_dup = tmp.path / "dup_q4.bin";
        const fs::path vocab_oob = tmp.path / "oob_q4.bin";
        auto write_ids = [](const fs::path& p, const std::vector<int32_t>& ids) {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize) (ids.size() * sizeof(int32_t)));
        };
        // Curated subset includes low IDs (including runner-up 5, excluding global winner 17) + high-ID 411
        std::vector<int32_t> cur_ids = {0, 1, 2, 3, 4, 5, 10, 20, 300, 411, 500, 511};
        write_ids(vocab_cur, cur_ids);
        write_ids(vocab_dup, {0, 5, 411, 5});
        write_ids(vocab_oob, {0, 5, 512});

        auto base_q4_opts = [&]() {
            Options o;
            o.model = q4_path.string();
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            return o;
        };

        // Ensure clean env for baseline checks
        ScopedEnv e_vf("STRATA_QWEN4_DRAFT_VOCAB_FILE", nullptr);
        ScopedEnv e_q4("STRATA_QWEN4_DRAFT_HEAD_Q4", nullptr);
        ScopedEnv e_h2("STRATA_QWEN4_DRAFT_HEAD2", nullptr);
        ScopedEnv e_dv("STRATA_POLY_DF2_VOCAB", nullptr);

        // Baseline: --no-draft and default-OFF MTP must produce bit-exact identical target eval logits
        std::vector<float> base_logits;
        int32_t base_pick = -1;
        int32_t base_draft = -1;
        {
            Options o = base_q4_opts();
            o.draft = false;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            base_logits.assign(eng->logits(), eng->logits() + eng->n_vocab());
            base_pick = most_likely(base_logits.data(), (int) base_logits.size());
        }
        {
            Options o = base_q4_opts();
            expect(o.draft_vocab_file.empty() && !o.draft_head_q4,
                   "poly.12: draft_vocab_file and draft_head_q4 default OFF");
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            base_draft = eng->draft(base_pick, 0, &prob);
            expect(exact && base_pick == 17 && base_draft == 17,
                   "poly.12: default-OFF Qwen4 MTP is bit-exact with --no-draft and drafts token 17");
        }

        // Feature 1 only (--draft-vocab-file): target logits 100% bit-exact, MTP drafts high-ID token 411
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: --draft-vocab-file keeps target logits bit-exact and remaps MTP draft to high-ID 411");
        }

        // Feature 2 only (--draft-head-q4): target logits 100% bit-exact, MTP Q4_0 draft head drafts token 17
        {
            Options o = base_q4_opts();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 17,
                   "poly.12: --draft-head-q4 keeps target logits bit-exact and drafts token 17 via Q4_0 head");
        }

        // Both orthogonal features together (--draft-vocab-file + --draft-head-q4): target bit-exact, drafts 411
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: --draft-vocab-file + --draft-head-q4 keeps target bit-exact and remaps Q4_0 draft to 411");
        }

        // All three poly.12 Qwen4 features stacked (--kv nvfp4 + --draft-vocab-file + --draft-head-q4 + CUDA graphs)
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        {
            int dev = 0, major = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
                Options o = base_q4_opts();
                o.graphs = true;
                o.kv_format = KvFmt::kNvfp4;
                o.draft_vocab_file = vocab_cur.string();
                o.draft_head_q4 = true;
                auto eng = Engine::open(o);
                const int32_t toks[2] = {1, 2};
                eng->eval(toks, 2, true);
                const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
                float prob = 0.f;
                const int32_t g0 = eng->draft(pick, 0, &prob);
                const int32_t next_tok = pick;
                eng->eval(&next_tok, 1, true);
                const int32_t g1 = eng->draft(most_likely(eng->logits(), eng->n_vocab()), 0, &prob);
                expect(pick == base_pick && g0 == 411 && g1 == 411 && std::isfinite(eng->logits()[pick]),
                       "poly.12: --kv nvfp4 + --draft-vocab-file + --draft-head-q4 + graphs stack cleanly");
            }
        }
#endif

        // Env var activation parity (STRATA_QWEN4_DRAFT_VOCAB_FILE + STRATA_QWEN4_DRAFT_HEAD_Q4=1)
        {
            ScopedEnv sv("STRATA_QWEN4_DRAFT_VOCAB_FILE", vocab_cur.string().c_str());
            ScopedEnv sq("STRATA_QWEN4_DRAFT_HEAD_Q4", "1");
            Options o = base_q4_opts();
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: STRATA_QWEN4_DRAFT_VOCAB_FILE + STRATA_QWEN4_DRAFT_HEAD_Q4=1 match CLI behavior");
        }

        // Fast-fail illegal parameter combinations
        auto expect_reject = [&](const Options& o, const char* substr, const char* label) {
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            o.draft_vocab = 128;
            expect_reject(o, "cannot be combined with --draft-vocab",
                          "poly.12: reject --draft-vocab-file + --draft-vocab");
        }
        {
            ScopedEnv sdv("STRATA_POLY_DF2_VOCAB", "128");
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            expect_reject(o, "cannot be combined with STRATA_POLY_DF2_VOCAB",
                          "poly.12: reject --draft-vocab-file + STRATA_POLY_DF2_VOCAB");
        }
        {
            ScopedEnv sh2("STRATA_QWEN4_DRAFT_HEAD2", "1");
            Options o1 = base_q4_opts();
            o1.draft_head_q4 = true;
            expect_reject(o1, "cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1",
                          "poly.12: reject --draft-head-q4 + STRATA_QWEN4_DRAFT_HEAD2=1");
            Options o2 = base_q4_opts();
            o2.draft_vocab_file = vocab_cur.string();
            expect_reject(o2, "cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1",
                          "poly.12: reject --draft-vocab-file + STRATA_QWEN4_DRAFT_HEAD2=1");
        }
        {
            ScopedEnv sq("STRATA_QWEN4_DRAFT_HEAD_Q4", "2");
            Options o = base_q4_opts();
            expect_reject(o, "expected 0 or 1", "poly.12: reject invalid STRATA_QWEN4_DRAFT_HEAD_Q4=2");
        }
        {
            Options o1 = base_q4_opts();
            o1.draft_vocab_file = (tmp.path / "does_not_exist.bin").string();
            expect_reject(o1, "cannot open draft vocabulary file", "poly.12: reject missing --draft-vocab-file");
            Options o2 = base_q4_opts();
            o2.draft_vocab_file = vocab_dup.string();
            expect_reject(o2, "duplicate token id", "poly.12: reject duplicate IDs in --draft-vocab-file");
            Options o3 = base_q4_opts();
            o3.draft_vocab_file = vocab_oob.string();
            expect_reject(o3, "out-of-range token id", "poly.12: reject out-of-range IDs in --draft-vocab-file");
        }
        {
            Options o1;
            o1.model = gemma_path.string();
            o1.max_context = 64;
            o1.prompt_batch = 32;
            o1.graphs = false;
            o1.kv_grow = false;
            o1.draft_head_q4 = true;
            expect_reject(o1, "supported only for qwen4exp", "poly.12: reject --draft-head-q4 on non-qwen4exp");
            Options o2 = o1;
            o2.draft_head_q4 = false;
            o2.draft_vocab_file = vocab_cur.string();
            expect_reject(o2, "supported only for qwen4exp", "poly.12: reject --draft-vocab-file on non-qwen4exp");
        }
    }

    // ---- #554: copy_rows_2d / copy_rows_2d_staged_1d parity (ROCm/clr#301 VMM-safe 2D row copies) ----
    {
        // 1. Qwen4 idx_pool geometry: r=4, key_b=512, n=1074 rows (>512 KiB VMM piece size from #554 repro)
        constexpr size_t kWidth = 512, kR = 4, kRows = 1074;
        constexpr size_t kHostPitch = kR * kWidth;
        std::vector<uint8_t> h_src(kRows * kHostPitch, 0xCC);
        for (size_t i = 0; i < kRows; ++i) {
            for (size_t b = 0; b < kWidth; ++b) {
                h_src[i * kHostPitch + b] = static_cast<uint8_t>((i * 131 + b * 17 + 5) & 0xFF);
            }
        }
        void* d_contig = nullptr;
        ck(cudaMalloc(&d_contig, kRows * kWidth), "#554 malloc contig");
        try {
            // H2D strided host -> contiguous device via staged 1D with small 64 KiB cap (forces multi-chunk)
            copy_rows_2d_staged_1d(d_contig, kWidth, h_src.data(), kHostPitch, kWidth, kRows,
                                   cudaMemcpyHostToDevice, "#554 staged h2d", /*stage_max=*/65536);
            // D2H contiguous device -> strided host via native copy_rows_2d and staged 1D (multi-chunk)
            std::vector<uint8_t> h_dst_native(kRows * kHostPitch, 0x5A);
            std::vector<uint8_t> h_dst_staged(kRows * kHostPitch, 0x5A);
            copy_rows_2d(h_dst_native.data(), kHostPitch, d_contig, kWidth, kWidth, kRows,
                         cudaMemcpyDeviceToHost, "#554 native d2h");
            copy_rows_2d_staged_1d(h_dst_staged.data(), kHostPitch, d_contig, kWidth, kWidth, kRows,
                                   cudaMemcpyDeviceToHost, "#554 staged d2h", /*stage_max=*/65536);
            bool idx_ok = (h_dst_native == h_dst_staged);
            for (size_t i = 0; idx_ok && i < kRows; ++i) {
                for (size_t b = 0; b < kWidth; ++b) {
                    if (h_dst_staged[i * kHostPitch + b] != h_src[i * kHostPitch + b]) { idx_ok = false; break; }
                }
                for (size_t b = kWidth; idx_ok && b < kHostPitch; ++b) {
                    if (h_dst_staged[i * kHostPitch + b] != 0x5A) { idx_ok = false; break; }
                }
            }
            expect(idx_ok, "#554: idx_pool (1074x512, host stride 2048) staged 1D H2D/D2H matches native 2D & keeps padding");

            // 2. Interleaved device KV geometry (spitch/dpitch > width): never corrupt inter-row bytes on H2D
            constexpr size_t kKvWidth = 256, kKvDevPitch = 768, kKvRows = 300;
            void* d_strided = nullptr;
            ck(cudaMalloc(&d_strided, kKvRows * kKvDevPitch), "#554 malloc strided");
            try {
                std::vector<uint8_t> d_init(kKvRows * kKvDevPitch, 0xA5);
                ck(cudaMemcpy(d_strided, d_init.data(), d_init.size(), cudaMemcpyHostToDevice), "#554 init strided");
                std::vector<uint8_t> h_kv_in(kKvRows * kKvWidth);
                for (size_t i = 0; i < h_kv_in.size(); ++i) h_kv_in[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
                copy_rows_2d_staged_1d(d_strided, kKvDevPitch, h_kv_in.data(), kKvWidth, kKvWidth, kKvRows,
                                       cudaMemcpyHostToDevice, "#554 strided dev h2d", /*stage_max=*/32768);
                // Verify device inter-row bytes remained untouched (0xA5)
                std::vector<uint8_t> d_readback(kKvRows * kKvDevPitch, 0);
                ck(cudaMemcpy(d_readback.data(), d_strided, d_readback.size(), cudaMemcpyDeviceToHost), "#554 readback");
                bool pad_intact = true;
                for (size_t i = 0; pad_intact && i < kKvRows; ++i) {
                    for (size_t b = 0; b < kKvWidth; ++b) {
                        if (d_readback[i * kKvDevPitch + b] != h_kv_in[i * kKvWidth + b]) { pad_intact = false; break; }
                    }
                    for (size_t b = kKvWidth; pad_intact && b < kKvDevPitch; ++b) {
                        if (d_readback[i * kKvDevPitch + b] != 0xA5) { pad_intact = false; break; }
                    }
                }
                expect(pad_intact, "#554: strided-device H2D writes exact rows and leaves interleaved layer bytes untouched");

                // D2H from strided device via staged 1D (multi-chunk) vs native copy_rows_2d
                std::vector<uint8_t> h_kv_out_native(kKvRows * kKvWidth, 0);
                std::vector<uint8_t> h_kv_out_staged(kKvRows * kKvWidth, 0);
                copy_rows_2d(h_kv_out_native.data(), kKvWidth, d_strided, kKvDevPitch, kKvWidth, kKvRows,
                             cudaMemcpyDeviceToHost, "#554 strided dev native d2h");
                copy_rows_2d_staged_1d(h_kv_out_staged.data(), kKvWidth, d_strided, kKvDevPitch, kKvWidth, kKvRows,
                                       cudaMemcpyDeviceToHost, "#554 strided dev staged d2h", /*stage_max=*/32768);
                expect(h_kv_out_staged == h_kv_in && h_kv_out_native == h_kv_in,
                       "#554: strided-device D2H staged 1D matches native 2D and original rows");

                // 3. Zero-row / zero-width no-op edge cases
                copy_rows_2d(nullptr, kHostPitch, nullptr, kWidth, kWidth, 0, cudaMemcpyDeviceToHost, "#554 noop n=0");
                copy_rows_2d_staged_1d(nullptr, kHostPitch, nullptr, kWidth, 0, kRows, cudaMemcpyHostToDevice, "#554 noop w=0");
                expect(true, "#554: copy_rows_2d zero-size edge cases are safe no-ops");
                cudaFree(d_strided);
            } catch (...) {
                cudaFree(d_strided);
                throw;
            }
            cudaFree(d_contig);
        } catch (...) {
            cudaFree(d_contig);
            throw;
        }
    }

    // 10. Issue #496: opt-in --ple-gguf PATH takes Qwen4's PLE n-gram table (per_layer_token_embd.weight) from a
    //     named GGUF (F32 / BF16 / Q8_0), works with --ple-direct and missing shard-2 splits, and fast-fails cleanly.
    {
        constexpr uint32_t kLayers = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleHeadDim = 64, kPleConvK = 4, kPleRows = 64;

        auto make_ple_vals = [&](float scale, uint32_t seed) {
            std::vector<float> vals((size_t) kPleRows * kPleHeadDim);
            uint32_t s = seed;
            for (float& x : vals) {
                s = s * 1664525u + 1013904223u;
                x = scale * (float) ((int) ((s >> 24) % 41u) - 20);
            }
            return vals;
        };
        const std::vector<float> ple_f32_a = make_ple_vals(0.05f, 7001u);
        const std::vector<float> ple_bf16_b = make_ple_vals(0.12f, 9007u);

        enum class PleInline { kF32A, kBf16B, kQ8C, kNone };
        auto write_q4_ple_model = [&](const fs::path& path, PleInline mode, uint32_t split_count = 1) {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            if (split_count > 1) {
                m.add_u32("split.no", 0u);
                m.add_u32("split.count", split_count);
            }
            m.add_u32("qwen4exp.block_count", kLayers);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});
            m.add_u32_arr("qwen4exp.ple.layers", {1u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 300;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            if (mode == PleInline::kF32A)
                m.add_f32_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_f32_a);
            else if (mode == PleInline::kBf16B)
                m.add_bf16_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_bf16_b);
            else if (mode == PleInline::kQ8C)
                m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, 12345u);

            for (uint32_t il = 0; il < kLayers; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 1) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.25f);
                }
                if (il == 0) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            m.write(path);
        };

        const fs::path m_f32 = tmp.path / "q4_ple_inline_f32.gguf";
        const fs::path m_bf16 = tmp.path / "q4_ple_inline_bf16.gguf";
        const fs::path m_q8 = tmp.path / "q4_ple_inline_q8.gguf";
        const fs::path m_split1 = tmp.path / "q4_ple_split-00001-of-00002.gguf";
        const fs::path m_renamed = tmp.path / "q4_ple_renamed_trunk.gguf";
        write_q4_ple_model(m_f32, PleInline::kF32A);
        write_q4_ple_model(m_bf16, PleInline::kBf16B);
        write_q4_ple_model(m_q8, PleInline::kQ8C);
        write_q4_ple_model(m_split1, PleInline::kNone, 2);
        write_q4_ple_model(m_renamed, PleInline::kNone, 2);

        const fs::path ext_f32 = tmp.path / "ple_ext_f32.gguf";
        const fs::path ext_bf16 = tmp.path / "ple_ext_bf16.gguf";
        const fs::path ext_q8 = tmp.path / "ple_ext_q8.gguf";
        const fs::path ext_empty = tmp.path / "ple_ext_empty.gguf";
        const fs::path ext_bad_dim = tmp.path / "ple_ext_bad_dim.gguf";
        const fs::path ext_short = tmp.path / "ple_ext_short.gguf";
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_f32_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_f32_a);
            g.write(ext_f32);
        }
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_bf16_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_bf16_b);
            g.write(ext_bf16);
        }
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, 12345u);
            g.write(ext_q8);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("unrelated.weight", {64, 4}, 1.0f);
            g.write(ext_empty);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("per_layer_token_embd.weight", {32, kPleRows}, 0.1f);
            g.write(ext_bad_dim);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("per_layer_token_embd.weight", {kPleHeadDim, 32}, 0.1f);
            g.write(ext_short);
        }

        const int32_t ple_toks[4] = {3, 7, 11, 19};
        auto run_ple = [&](const fs::path& model, const std::string& ple_gguf, bool ple_direct = false) {
            Options o;
            o.model = model.string();
            o.ple_gguf = ple_gguf;
            o.ple_direct = ple_direct;
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            auto eng = Engine::open(o);
            eng->eval(ple_toks, 4, true);
            std::vector<float> out(eng->logits(), eng->logits() + eng->n_vocab());
            return out;
        };

        const std::vector<float> ref_f32 = run_ple(m_f32, "");
        const std::vector<float> ref_bf16 = run_ple(m_bf16, "");
        const std::vector<float> ref_q8 = run_ple(m_q8, "");
        bool ref_finite = !ref_f32.empty();
        for (float v : ref_f32) ref_finite = ref_finite && std::isfinite(v);
        expect(ref_finite && ref_f32 != ref_bf16 && ref_f32 != ref_q8,
               "#496: synthetic Qwen4-PLE baseline finite and sensitive to PLE table values");

        // Same F32 table via --ple-gguf (with split.no=1/count=2) is bit-exact with inline default
        expect(run_ple(m_f32, ext_f32.string()) == ref_f32,
               "#496: --ple-gguf F32 override matches inline F32 table bit-exact");
        // BF16 and Q8_0 overrides over an existing embedded F32 table match inline BF16/Q8_0 bit-exact
        expect(run_ple(m_f32, ext_bf16.string()) == ref_bf16,
               "#496: --ple-gguf BF16 override replaces embedded table and matches inline BF16 bit-exact");
        expect(run_ple(m_f32, ext_q8.string()) == ref_q8,
               "#496: --ple-gguf Q8_0 override replaces embedded table and matches inline Q8_0 bit-exact");
        // Missing shard-2 of a 2-shard split + renamed 1-of-2 trunk both load cleanly with --ple-gguf
        expect(run_ple(m_split1, ext_bf16.string()) == ref_bf16,
               "#496: --ple-gguf loads 00001-of-00002 trunk when shard 2 is absent from disk");
        expect(run_ple(m_renamed, ext_q8.string()) == ref_q8,
               "#496: --ple-gguf loads renamed 1-of-2 trunk with standalone Q8_0 table");
#if !defined(STRATA_GPU_METAL)
        // --ple-gguf + --ple-direct matches mmap --ple-gguf bit-exact
        expect(run_ple(m_split1, ext_q8.string(), true) == ref_q8,
               "#496: --ple-gguf + --ple-direct matches mmap Q8_0 table bit-exact");
#endif

        // Fast-fail rejections (missing shard 2 without --ple-gguf, bad --ple-gguf files, non-PLE / non-Qwen4)
        auto expect_ple_reject = [&](const fs::path& model, const std::string& ple_gguf, const char* substr,
                                     const char* label) {
            Options o;
            o.model = model.string();
            o.ple_gguf = ple_gguf;
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        expect_ple_reject(m_split1, "", "cannot open", "#496: missing shard 2 still fails without --ple-gguf");
        expect_ple_reject(m_f32, (tmp.path / "no_such_ple.gguf").string(), "cannot open",
                          "#496: reject missing --ple-gguf file");
        expect_ple_reject(m_f32, ext_empty.string(), "per_layer_token_embd.weight",
                          "#496: reject --ple-gguf missing per_layer_token_embd.weight");
        expect_ple_reject(m_f32, ext_bad_dim.string(), "per_layer_token_embd.weight",
                          "#496: reject --ple-gguf wrong ple_head_dim");
        expect_ple_reject(m_f32, ext_short.string(), "exceeds per_layer_token_embd rows",
                          "#496: reject --ple-gguf with too few rows");
        expect_ple_reject(tmp.path / "qwen4_synth.gguf", ext_f32.string(), "no PLE n-gram table",
                          "#496: reject --ple-gguf on Qwen4 model without PLE");
        expect_ple_reject(gemma_path, ext_f32.string(), "supported only for qwen4exp",
                          "#496: reject --ple-gguf on non-qwen4exp model");
    }

    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}

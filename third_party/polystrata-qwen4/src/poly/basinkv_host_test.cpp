// src/poly/basinkv_host_test.cpp - Host-only unit tests for BasinKV config, partitioning,
// footprint estimation, and deterministic WHT sign generation (runs without GPU).
#include "basinkv.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
        ++g_failures;
    } catch (const std::exception&) {
    }
}

void test_partition_window() {
    int32_t sink = 0, sparse = 0, local = 0;

    basinkv_partition_window(2048, 16, sink, sparse, local);
    expect_true(sink == 4 && sparse == 112 && local == 12, "2048/16 -> 4 + 112 + 12 = 128");
    expect_true((sink + sparse + local) * 16 == 2048, "2048 sum");

    basinkv_partition_window(4096, 16, sink, sparse, local);
    expect_true(sink == 4 && sparse == 240 && local == 12, "4096/16 -> 4 + 240 + 12 = 256");

    basinkv_partition_window(256, 16, sink, sparse, local);
    expect_true(sink >= 1 && sparse >= 1 && local >= 2, "256/16 compact window valid");
    expect_true((sink + sparse + local) * 16 == 256, "256 sum");

    expect_throws([&] { basinkv_partition_window(0, 16, sink, sparse, local); }, "resident=0 throws");
    expect_throws([&] { basinkv_partition_window(128, 16, sink, sparse, local); }, "resident=128 throws");
    expect_throws([&] { basinkv_partition_window(300, 16, sink, sparse, local); }, "non-multiple of 256 throws");
}

void test_parsers() {
    expect_true(basinkv_parse_index_mode("quest") == BasinIndexMode::kQuestInt8, "parse quest");
    expect_true(basinkv_parse_index_mode("quest_int8") == BasinIndexMode::kQuestInt8, "parse quest_int8");
    expect_true(basinkv_parse_index_mode("sphere") == BasinIndexMode::kSphereInt4, "parse sphere");
    expect_true(basinkv_parse_index_mode("sphere_int4") == BasinIndexMode::kSphereInt4, "parse sphere_int4");
    expect_throws([] { (void) basinkv_parse_index_mode("bogus"); }, "unknown index throws");

    expect_true(basinkv_parse_host_quant("int8") == BasinHostQuant::kInt8, "parse int8");
    expect_true(basinkv_parse_host_quant("wht_int4") == BasinHostQuant::kWhtInt4, "parse wht_int4");
    expect_true(basinkv_parse_host_quant("wht4") == BasinHostQuant::kWhtInt4, "parse wht4");
    expect_throws([] { (void) basinkv_parse_host_quant("fp4"); }, "unknown quant throws");

    expect_true(std::string(basinkv_index_mode_name(BasinIndexMode::kQuestInt8)) == "quest", "quest name");
    expect_true(std::string(basinkv_index_mode_name(BasinIndexMode::kSphereInt4)) == "sphere", "sphere name");
    expect_true(std::string(basinkv_host_quant_name(BasinHostQuant::kInt8)) == "int8", "int8 name");
    expect_true(std::string(basinkv_host_quant_name(BasinHostQuant::kWhtInt4)) == "wht_int4", "wht_int4 name");
}

void test_validate_and_alpha() {
    BasinKvConfig cfg;
    cfg.n_layers = 11;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.max_seq_len = 131072;
    basinkv_validate_config(cfg);
    expect_true(std::fabs(cfg.effective_alpha() - 0.25f) < 1e-6f, "auto alpha for D=256 is 0.25");
    expect_true(cfg.effective_rope_dim() == 64, "effective_rope_dim=64");
    expect_true(cfg.resident_tokens() == 2048, "default resident_tokens=2048");
    expect_true(cfg.max_blocks() == 8192, "131072/16 = 8192 blocks");

    BasinKvConfig c128 = cfg;
    c128.head_dim = 128;
    c128.rope_dim = -1;
    basinkv_validate_config(c128);
    expect_true(std::fabs(c128.effective_alpha() - 1.0f) < 1e-6f, "auto alpha for D=128 is 1.0");
    expect_true(c128.effective_rope_dim() == 128, "default rope_dim=head_dim");

    BasinKvConfig bad = cfg;
    bad.n_head_q = 15;
    expect_throws([&] { basinkv_validate_config(bad); }, "n_head_q not divisible by n_head_kv throws");

    bad = cfg;
    bad.head_dim = 96;
    bad.index_mode = BasinIndexMode::kSphereInt4;
    expect_throws([&] { basinkv_validate_config(bad); }, "unsupported WHT head_dim throws");

    bad = cfg;
    bad.transfer_cap = 65;
    expect_throws([&] { basinkv_validate_config(bad); }, "transfer_cap > 64 throws");

    bad = cfg;
    bad.quest_alpha = 1.5f;
    expect_throws([&] { basinkv_validate_config(bad); }, "quest_alpha > 1 throws");

    bad = cfg;
    bad.sphere_beta = -0.1f;
    expect_throws([&] { basinkv_validate_config(bad); }, "sphere_beta < 0 throws");

    expect_true(basinkv_wht_dim_supported(64) && basinkv_wht_dim_supported(128) &&
                    basinkv_wht_dim_supported(192) && basinkv_wht_dim_supported(256) &&
                    basinkv_wht_dim_supported(320) && basinkv_wht_dim_supported(512),
                "all WHT dims supported");
    expect_true(!basinkv_wht_dim_supported(96) && !basinkv_wht_dim_supported(1024), "non-WHT dims rejected");
}

void test_footprint() {
    BasinKvConfig q_cfg;
    q_cfg.n_layers = 10;
    q_cfg.n_head_q = 16;
    q_cfg.n_head_kv = 2;
    q_cfg.head_dim = 256;
    q_cfg.max_seq_len = 131072;
    q_cfg.index_mode = BasinIndexMode::kQuestInt8;
    q_cfg.host_quant = BasinHostQuant::kInt8;

    BasinKvConfig s_cfg = q_cfg;
    s_cfg.index_mode = BasinIndexMode::kSphereInt4;
    s_cfg.host_quant = BasinHostQuant::kWhtInt4;

    const BasinKvFootprint qfp = basinkv_estimate_footprint(q_cfg);
    const BasinKvFootprint sfp = basinkv_estimate_footprint(s_cfg);

    // Hot KV: 10 layers * 2 (K+V) * 2048 tok * 2 heads * 256 dim * 2 B = 40 MiB exact
    expect_true(qfp.gpu_hot_kv_bytes == 40ULL * 1024ULL * 1024ULL, "Qwen3.6 10-layer hot slab is 40 MiB");
    expect_true(sfp.gpu_hot_kv_bytes == qfp.gpu_hot_kv_bytes, "hot slab unchanged by index/host quant");

    // SphereIndex INT4 is ~3.82x smaller than Quest INT8
    const double idx_ratio = double(qfp.gpu_index_bytes) / double(sfp.gpu_index_bytes);
    expect_true(idx_ratio > 3.7 && idx_ratio < 3.9, "SphereIndex ~3.8x smaller than Quest");

    // WHT-INT4 host KV is ~1.97x smaller than INT8 host KV
    const double host_ratio = double(qfp.host_pinned_bytes) / double(sfp.host_pinned_bytes);
    expect_true(host_ratio > 1.94 && host_ratio < 2.00, "WHT-INT4 host ~1.97x smaller than INT8");

    // Total GPU VRAM for 10 layers at 128K is tiny (< 140 MiB Quest, < 70 MiB Sphere)
    expect_true(qfp.gpu_total_bytes < 140ULL * 1024ULL * 1024ULL, "Quest GPU total < 140 MiB at 128K");
    expect_true(sfp.gpu_total_bytes < 70ULL * 1024ULL * 1024ULL, "Sphere GPU total < 70 MiB at 128K");
}

void test_wht_signs() {
    std::vector<float> a, b;
    basinkv_generate_wht_signs(256, 2026ULL, a);
    basinkv_generate_wht_signs(256, 2026ULL, b);
    expect_true(a.size() == 256 && a == b, "WHT signs deterministic");
    int pos = 0, neg = 0;
    for (float v : a) {
        expect_true(v == 1.0f || v == -1.0f, "WHT sign is +/-1");
        if (v > 0.f) ++pos;
        else ++neg;
    }
    expect_true(pos > 90 && neg > 90, "WHT signs roughly balanced");
}

}  // namespace

int main() {
    test_partition_window();
    test_parsers();
    test_validate_and_alpha();
    test_footprint();
    test_wht_signs();
    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_host_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_host_test: ALL PASSED\n");
    return 0;
}

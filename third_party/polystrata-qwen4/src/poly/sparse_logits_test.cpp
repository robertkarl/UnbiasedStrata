// src/poly/sparse_logits_test.cpp - CPU unit tests for STPK v1 sparse logit summarization & serialization.
#include "sparse_logits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check(bool ok, const char* what, double val = 0.0) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (val=%.6g)\n", what, val);
        std::exit(1);
    }
}

void ref_log_softmax(const std::vector<float>& logits, std::vector<double>& out_logp, double& out_lse) {
    double m = -std::numeric_limits<double>::infinity();
    for (float v : logits) {
        if (std::isfinite(v) && (double) v > m) m = (double) v;
    }
    double s = 0.0;
    for (float v : logits) {
        if (std::isfinite(v)) s += std::exp((double) v - m);
    }
    out_lse = m + std::log(s);
    out_logp.resize(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        out_logp[i] = std::isfinite(logits[i]) ? ((double) logits[i] - out_lse) : -std::numeric_limits<double>::infinity();
    }
}

void test_numerical_stability() {
    using namespace strata::poly;
    SparseScratch scratch;
    SparseRecord rec;

    for (float shift : {1.0e4f, -1.0e4f, 0.0f}) {
        std::vector<float> logits = {shift + 2.5f, shift - 1.0f, shift + 0.25f, shift - 3.5f, shift + 2.5f};
        std::vector<double> ref_lp;
        double ref_lse = 0.0;
        ref_log_softmax(logits, ref_lp, ref_lse);

        summarize_sparse_logits(logits.data(), (int) logits.size(), 3, 7, 10, 2, scratch, rec);
        check(std::fabs((double) rec.logsumexp - ref_lse) < 1e-3, "logsumexp matches float64 under shift",
              std::fabs((double) rec.logsumexp - ref_lse));
        check(std::fabs((double) rec.target_logp - ref_lp[2]) < 1e-6, "target_logp matches float64",
              std::fabs((double) rec.target_logp - ref_lp[2]));
        // Tie-break: index 0 and 4 both have shift + 2.5f, so 0 must precede 4.
        check(rec.topk_ids.size() == 3 && rec.topk_ids[0] == 0 && rec.topk_ids[1] == 4 && rec.topk_ids[2] == 2,
              "tie-break orders lowest token id first", (double) rec.topk_ids[0]);
        double sum_p = 0.0;
        for (float lp : rec.topk_logps) sum_p += std::exp((double) lp);
        check(std::fabs(sum_p + (double) rec.tail_mass - 1.0) < 1e-5, "tail_mass conserves probability under shift",
              sum_p + (double) rec.tail_mass);
    }
}

void test_padded_inf_and_nan() {
    using namespace strata::poly;
    SparseScratch scratch;
    SparseRecord rec;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> logits(16, neg_inf);
    logits[3] = 4.0f;
    logits[7] = 1.5f;
    logits[11] = -0.5f;
    logits[12] = qnan;   // padded / corrupt tail slot must be ignored cleanly
    logits[15] = neg_inf;

    std::vector<double> ref_lp;
    double ref_lse = 0.0;
    ref_log_softmax(logits, ref_lp, ref_lse);

    // Target inside padded -inf slot -> -inf without NaN
    summarize_sparse_logits(logits.data(), 16, 4, 42, 1, 14, scratch, rec);
    check(std::isfinite(rec.logsumexp) && std::fabs((double) rec.logsumexp - ref_lse) < 1e-5,
          "padded -inf/NaN slots do not poison logsumexp", rec.logsumexp);
    check(rec.target_logp == neg_inf && !std::isnan(rec.target_logp), "padded target yields -inf without NaN");
    check(rec.topk_ids[0] == 3 && rec.topk_ids[1] == 7 && rec.topk_ids[2] == 11 && rec.topk_ids[3] == -1,
          "padded -inf/NaN slots excluded from top-k and unfilled slots marked -1", (double) rec.topk_ids[3]);
    check(std::fabs((double) rec.tail_mass) < 1e-6, "all finite slots in top-k => zero tail_mass", rec.tail_mass);
}

void test_large_vocab_topk_and_conservation() {
    using namespace strata::poly;
    constexpr int V = 201024;
    constexpr int K = 128;
    std::mt19937 rng(20261201);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    std::vector<float> logits(V);
    for (int i = 0; i < 200058; ++i) logits[i] = dist(rng);
    for (int i = 200058; i < V; ++i) logits[i] = -std::numeric_limits<float>::infinity();
    logits[12345] = 18.5f;
    logits[99999] = 18.5f;
    logits[500] = 19.25f;

    std::vector<double> ref_lp;
    double ref_lse = 0.0;
    ref_log_softmax(logits, ref_lp, ref_lse);

    std::vector<int32_t> brute(200058);
    std::iota(brute.begin(), brute.end(), 0);
    std::sort(brute.begin(), brute.end(), [&](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });

    SparseScratch scratch;
    SparseRecord rec;
    summarize_sparse_logits(logits.data(), V, K, 1024, 50, 99999, scratch, rec);

    for (int k = 0; k < K; ++k) {
        check(rec.topk_ids[(size_t) k] == brute[(size_t) k], "large vocab top-k id matches brute-force sort", (double) k);
        check(std::fabs((double) rec.topk_logps[(size_t) k] - ref_lp[(size_t) brute[(size_t) k]]) < 1e-5,
              "large vocab top-k logp matches float64", (double) k);
    }
    check(std::fabs((double) rec.target_logp - ref_lp[99999]) < 1e-5, "large vocab target_logp exact");
    double sum_p = 0.0;
    for (float lp : rec.topk_logps) sum_p += std::exp((double) lp);
    check(std::fabs(sum_p + (double) rec.tail_mass - 1.0) < 1e-5, "large vocab tail_mass conserves mass",
          sum_p + (double) rec.tail_mass);
}

void test_stpk_binary_roundtrip_and_jsonl() {
    using namespace strata::poly;
    namespace fs = std::filesystem;

    const fs::path tmp = fs::temp_directory_path() / "poly_sparse_logits_test.stpk";
    constexpr int K = 128;
    constexpr int V = 200058;

    std::vector<SparseRecord> sent(3);
    for (int r = 0; r < 3; ++r) {
        sent[(size_t) r].pos = (uint32_t) (4096 + r);
        sent[(size_t) r].token_id = 100 + r;
        sent[(size_t) r].target_token_id = (r == 2) ? -1 : (200 + r);
        sent[(size_t) r].target_logp = (r == 2) ? -std::numeric_limits<float>::infinity() : (-1.25f - 0.5f * r);
        sent[(size_t) r].logsumexp = 12.5f + 0.1f * r;
        sent[(size_t) r].tail_mass = 0.0025f * (r + 1);
        sent[(size_t) r].topk_ids.resize(K);
        sent[(size_t) r].topk_logps.resize(K);
        for (int k = 0; k < K; ++k) {
            sent[(size_t) r].topk_ids[(size_t) k] = r * 1000 + k;
            sent[(size_t) r].topk_logps[(size_t) k] = -0.1f * (k + 1);
        }
    }

    {
        SparseWriter w;
        w.open(tmp.string(), K, V, 4096);
        for (const auto& rec : sent) w.write(rec);
        w.close();
    }

    {
        SparseReader r;
        r.open(tmp.string());
        const SparseHeader& h = r.header();
        check(std::string(h.magic, 4) == "STPK", "STPK magic");
        check(h.version == 1, "STPK version == 1");
        check(h.header_bytes == 64, "STPK header_bytes == 64");
        check(h.top_k == K, "STPK top_k == 128");
        check(h.n_vocab == V, "STPK n_vocab matches");
        check(h.n_records == 3, "STPK n_records patched to 3");
        check(h.record_bytes == 24 + 8 * K, "STPK record_bytes == 24 + 8*K");
        check(h.eval_start_pos == 4096, "STPK eval_start_pos == 4096");

        SparseRecord got;
        for (int idx = 0; idx < 3; ++idx) {
            check(r.read_next(got), "read_next returns true");
            const auto& exp = sent[(size_t) idx];
            check(got.pos == exp.pos && got.token_id == exp.token_id && got.target_token_id == exp.target_token_id,
                  "round-trip metadata matches");
            check((std::isinf(got.target_logp) && std::isinf(exp.target_logp)) || got.target_logp == exp.target_logp,
                  "round-trip target_logp bit-exact");
            check(got.logsumexp == exp.logsumexp && got.tail_mass == exp.tail_mass, "round-trip lse/tail bit-exact");
            check(got.topk_ids == exp.topk_ids && got.topk_logps == exp.topk_logps, "round-trip topk bit-exact");
        }
        check(!r.read_next(got), "read_next returns false at EOF");
    }

    const std::string line = format_sparse_record_jsonl(sent[2]);
    check(line.find("\"target_logp\":null") != std::string::npos, "JSONL serializes -inf as null");
    check(line.find("\"pos\":4098") != std::string::npos, "JSONL includes pos");

    std::error_code ec;
    fs::remove(tmp, ec);
}

}  // namespace

int main() {
    test_numerical_stability();
    test_padded_inf_and_nan();
    test_large_vocab_topk_and_conservation();
    test_stpk_binary_roundtrip_and_jsonl();
    std::printf("sparse_logits_test: %d checks passed\n", g_checks);
    return 0;
}

// src/poly/sampler.hpp - token sampling, repetition penalties, and per-request logit_bias (#436) for strata-poly.
#pragma once

#include "engine.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
    std::vector<std::pair<int32_t, float>> logit_bias;   ///< per-request (token_id, bias) pairs (#436); <= -100 excludes
};

/// Parse `id:bias,id:bias,...` into `out`. Empty string succeeds with empty `out`.
/// Rejects malformed syntax, negative/overflow IDs, or non-finite biases.
inline bool parse_logit_bias(const char* s, std::vector<std::pair<int32_t, float>>& out) {
    out.clear();
    if (!s || *s == '\0') return true;
    while (*s != '\0') {
        char* end = nullptr;
        const long long id = std::strtoll(s, &end, 10);
        if (end == s || *end != ':' || id < 0 || id > INT32_MAX) {
            out.clear();
            return false;
        }
        s = end + 1;
        const float bias = std::strtof(s, &end);
        if (end == s || !std::isfinite(bias)) {
            out.clear();
            return false;
        }
        out.emplace_back((int32_t) id, bias);
        s = end;
        if (*s == ',') {
            ++s;
            if (*s == '\0') {
                out.clear();
                return false;
            }
        } else if (*s != '\0') {
            out.clear();
            return false;
        }
    }
    return true;
}

// llama.cpp's sampler chain in its default order: logit_bias, penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    /// pick() is most_likely() of the logits as they are: no temperature, no penalty, and no logit_bias.
    static bool greedy(const Sampling& s) { return s.temperature <= 0.f && !penalizes(s) && s.logit_bias.empty(); }

    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        const bool biased = !s.logit_bias.empty();
        const bool pen = penalizes(s);
        if (biased || pen) {
            pen_.assign(logits, logits + n_vocab);
            if (biased) apply_logit_bias(s);
            if (pen) penalize(s, history);
            logits = pen_.data();
        }
        if (s.temperature <= 0.f) return most_likely(logits, n_vocab);

        // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
        // worst of the k so far, which is the heap's first; most of a vocabulary never does.
        auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (cand_.size() == k) {
                if (!(logits[i] > cand_.front().logit)) continue;   // an equal with a higher id is no better
                std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                cand_.back() = {logits[i], i};
            } else {
                cand_.push_back({logits[i], i});
            }
            std::push_heap(cand_.begin(), cand_.end(), by_logit);
        }
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);

        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        softmax();
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

private:
    struct Cand {
        float logit;
        int id;
    };

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // on pen_, the logits' copy (before penalties, matching docs/LOGIT_BIAS.md)
    void apply_logit_bias(const Sampling& s) {
        for (const auto& [id, bias] : s.logit_bias) {
            if (id < 0 || (size_t) id >= pen_.size() || !std::isfinite(bias)) continue;
            pen_[(size_t) id] = (bias <= -100.f) ? -INFINITY : (pen_[(size_t) id] + bias);
        }
    }

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const std::vector<int32_t>& history) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = history.size() - n; i < history.size(); ++i) {
            const int32_t id = history[i];
            if (id >= 0 && (size_t) id < pen_.size()) ++seen_[id];
        }
        for (const auto& [id, count] : seen_) {
            float& l = pen_[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        if (std::isfinite(mx)) {
            for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            const double u = 1.0 / (double) cand_.size();
            for (double& p : p_) p = u;
            return;
        }
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
};

}  // namespace strata::poly

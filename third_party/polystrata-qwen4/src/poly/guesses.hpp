// src/poly/guesses.hpp - a round's guesses from the draft block: whether it is asked, and how many join the window.
//
// A round feeds the token the model wrote and, when they pay, guesses at what follows it (Engine::window).  The
// block guesses, each guess from the one before.  A guess joins the window while the window is then expected to
// write more tokens a millisecond.  The chance that the guesses up to it are all right is the product of the
// block's own, and what a token more costs is what the rounds so far have measured: what a round takes, by the
// tokens of its window, and what asking the block takes.
//
// A length the rule gives up is not run, and a block that is not asked takes no time, so a time that once stopped
// the guesses was never measured again: one slow stretch ended the guessing for the rest of an answer.  The
// stretch can be a busy machine, or the first answer after a start, when the model's pages still come from the
// disk.  So a time older than kFresh rounds is not believed.  Until its length is run again a token more counts
// as the policy counts one it has not seen, and asking as free, and the time measured then stands as it is.  A
// round among fresh ones counts for twice the time before it at most, so one stall moves a time by a tenth.
//
// Nothing here knows the model or the engine.
#pragma once

#include "strata/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata::poly {

// Whether asking the block pays at all.  A guess costs a run of the block before it is known to be worth a
// window, and a window costs more the less its layers' matrices like several tokens at once, so with some
// models, or with most experts on the CPU, an answer is written faster without the block.  The tokens a
// millisecond of the rounds that asked it and of the rounds that did not are compared, and the side that is
// behind still gets a round now and then, so that it stays measured; its few rounds each count for more, so
// that both sides remember about as long a stretch of the answer.  How often depends on what the round
// costs.  The block behind is asked every 8th round: that costs little, and a stretch of text it guesses
// badly ends.  A round without the block costs the most where the block is far ahead: every 96th when it is
// more than a tenth ahead, else every 24th.  The block's first rounds are not counted: its windows are short
// until the policy has seen some.
struct Gate {
    double tokens[2] = {}, ms[2] = {};   // [asked]: sums that forget
    int seen[2] = {};
    long long rounds = 0;
    bool pays = true;

    bool ask() {
        ++rounds;
        if (seen[1] < 24) return true;
        if (seen[0] < 2) return false;
        const double with = tokens[1] * ms[0], without = tokens[0] * ms[1];   // the two rates, over one divisor
        pays = pays ? with >= 0.90 * without : with >= without;
        return rounds % (!pays ? 4 : with > 1.05 * without ? 96 : 32) == 0 ? !pays : pays;
    }
    void saw(bool asked, int n, double round_ms) {
        if (++seen[asked] <= 8 && asked) return;
        const double keep = asked == pays ? 0.97 : 0.7;
        tokens[asked] = tokens[asked] * keep + n;
        ms[asked] = ms[asked] * keep + round_ms;
    }
};

class Guesses {
public:
    static constexpr int kFresh = 32;             ///< the rounds for which a time is believed
    /// A token more, of a token alone, where it is not measured: the step of the policy's shape (draft_policy.cpp).
    static constexpr double kUnmeasured = 0.35;

    Gate gate;

    /// A round begins.  `blocks`: the block may be asked in it.  `at_once`: the first draft call makes the whole
    /// block's guesses and the later ones only read them.  Returns whether it is asked at all.
    bool begin(bool blocks, const spec::DraftPolicy& policy, bool at_once = false) {
        ++round_;
        blocks_ = blocks;
        at_once_ = at_once;
        asked_ = 0;
        round_ask_ms_ = 0.0;
        prev_ask_ms_ = ask_ms_;
        prev_asked_at_ = asked_at_;
        sure_ = tokens_ = 1.0;
        one_ = at_[1] ? ms_[1] : policy.cost_ms(1);   // a token alone is the measure, old or not
        return blocks && gate.ask();
    }

    /// Whether the block is asked for a guess more, the window having n of them.
    bool wants(int n) {
        const int to = n + 2;   // the window's tokens with this guess
        more_ = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.2, 0.8) : kUnmeasured;
        // asking takes time too: not when a guess the block were sure of would not pay for it (with at_once, only
        // the first call runs the block; later guesses are already computed)
        const double ask = measured_ && fresh(asked_at_) && (!at_once_ || n == 0) ? ask_ms_ : 0.0;
        return sure_ * round_ms(to - 1) > tokens_ * (more_ * one_ + ask);
    }

    /// The block's guess after n others, right with probability p; asking took `ms`.  Returns whether it joins
    /// the window.
    bool takes(int n, double p, double ms) {
        round_ask_ms_ += ms;
        if (ms > 0.0 && (!at_once_ || n == 0)) {
            ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
            asked_at_ = round_;
        } else if (ms == 0.0 && asked_at_) {
            asked_at_ = round_;
        }
        ++asked_;
        sure_ *= p;
        if (sure_ * round_ms(n + 1) <= tokens_ * more_ * one_) return false;
        tokens_ += sure_;
        return true;
    }

    /// AngelSpec D-cut: given an at-once block drafter's n draft probabilities p[0..n-1] (computed in `ask_ms` ms, or
    /// 0 when fused into the prior verify pass), choose the verification depth k in [0, n] maximizing expected
    /// tokens / ms using online per-position confidence calibration and measured verify latencies.
    int choose_block(const float* p, int n, double ask_ms) {
        n = std::clamp(n, 0, kMaxD);
        round_ask_ms_ += ask_ms;
        if (ask_ms > 0.0) {
            ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ask_ms, 2.0 * ask_ms_) - ask_ms_) : ask_ms;
            asked_at_ = round_;
        } else if (asked_at_) {
            asked_at_ = round_;   // keep measured draft cost fresh across consecutive fused single-sync rounds
        }
        asked_ = n;
        for (int i = 0; i < n; ++i) last_p_[i] = p[i];
        last_n_ = n;
        if (n <= 0) return 0;

        // Estimate marginal verify cost per extra token from fresh measured latencies
        const double step = estimate_step_ms(n + 1);
        const double ask_base = fresh(asked_at_) ? ask_ms_ : 0.0;
        auto cost_for = [&](int t) -> double {
            if (t <= 1) return ask_base + one_;
            if (knows(t)) return ask_base + ms_[t];
            // Interpolate if bracketed by two fresh measurements, else extrapolate with measured marginal slope
            int lo = -1, hi = -1;
            for (int j = t - 1; j >= 1; --j)
                if (j == 1 || knows(j)) {
                    lo = j;
                    break;
                }
            for (int j = t + 1; j <= spec::DraftPolicy::kMaxT; ++j)
                if (knows(j)) {
                    hi = j;
                    break;
                }
            if (lo >= 1 && hi > lo) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                const double vhi = ms_[hi];
                return ask_base + vlo + (vhi - vlo) * double(t - lo) / double(hi - lo);
            }
            if (lo >= 1) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                return ask_base + vlo + step * double(t - lo);
            }
            return ask_base + one_ + step * double(t - 1);
        };

        int best_k = 0;
        double best_rate = 1.0 / std::max(1e-6, cost_for(1));
        double joint = 1.0;
        double exp_tok = 1.0;
        for (int k = 1; k <= n; ++k) {
            const double pk = std::clamp(double(p[k - 1]) * cal(k - 1), 0.0, 0.995);
            joint *= pk;
            exp_tok += joint;
            const double rate = exp_tok / std::max(1e-6, cost_for(1 + k));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    /// Update online per-position acceptance calibration after verifying `sent` draft tokens and accepting `right`.
    void observe_block(int sent, int right) {
        const int tested = std::min({sent, last_n_, right + 1});
        for (int i = 0; i < tested; ++i) {
            const double q = std::clamp(double(last_p_[i]), 0.01, 0.999);
            const double y = i < right ? 1.0 : 0.0;
            pred_sum_[i] = pred_sum_[i] * 0.95 + q;
            acc_sum_[i] = acc_sum_[i] * 0.95 + y;
        }
    }

    bool has_ask_ms() const { return fresh(asked_at_) && ask_ms_ > 0.0; }

    static bool dcut_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_DCUT");
            return !v || v[0] != '0';
        }();
        return on;
    }

    /// The round is over: a window of t tokens wrote `wrote` of them in `ms`.  Returns the time as it counts,
    /// which is the policy's too: none for a round that recorded launches, which took many rounds' time.
    /// `fused`: true when the window also ran the next round's draft block inside the same GPU sync.
    double end(int t, int wrote, double ms, bool recorded, bool fused = false) {
        if (recorded) {
            ask_ms_ = prev_ask_ms_;
            asked_at_ = prev_asked_at_;
            return 0.0;
        }
        t = std::clamp(t, 1, spec::DraftPolicy::kMaxT);
        // ms_[t] tracks verify time without draft time so fused single-sync drafts do not inflate marginal verify cost
        const double fused_draft_ms = (fused && fresh(asked_at_)) ? ask_ms_ : 0.0;
        const double vms = std::max(0.0, ms - round_ask_ms_ - fused_draft_ms);
        const double sample = knows(t) ? std::min(vms, 2.0 * ms_[t]) : vms;
        ms_[t] = knows(t) ? ms_[t] + 0.1 * (sample - ms_[t]) : sample;
        at_[t] = round_;
        measured_ = true;
        const double ask_cap = asked_ > 0 && fresh(asked_at_)
                                   ? std::min(round_ask_ms_, 2.0 * ask_ms_ * (at_once_ ? 1 : asked_))
                                   : round_ask_ms_;
        const double seen_ms = sample + ask_cap + fused_draft_ms;
        if (blocks_) gate.saw(asked_ > 0, wrote, seen_ms);
        return seen_ms;
    }

private:
    static constexpr int kMaxD = spec::DraftPolicy::kMaxT;
    bool fresh(long long at) const { return at && round_ - at <= kFresh; }
    bool knows(int t) const { return t >= 1 && t <= spec::DraftPolicy::kMaxT && fresh(at_[t]); }
    double cal(int i) const { return std::clamp((acc_sum_[i] + 8.0) / (pred_sum_[i] + 8.0), 0.75, 1.15); }
    double estimate_step_ms(int max_t) const {
        int hi = -1;
        for (int t = std::min(max_t, spec::DraftPolicy::kMaxT); t >= 2; --t)
            if (knows(t)) {
                hi = t;
                break;
            }
        if (hi >= 2 && one_ > 0.0) {
            const double slope = (ms_[hi] - one_) / double(hi - 1);
            return std::clamp(slope, 0.16 * one_, 0.95 * one_);
        }
        return 0.25 * one_;
    }
    // what a round with a window of t tokens takes: as measured, or a token more than the next shorter one
    double round_ms(int t) const { return t <= 1 ? one_ : knows(t) ? ms_[t] : round_ms(t - 1) + kUnmeasured * one_; }

    long long round_ = 0;                            // the first is 1
    double ms_[spec::DraftPolicy::kMaxT + 1] = {};   // a round's verify time by its window's tokens
    long long at_[spec::DraftPolicy::kMaxT + 1] = {};   // the round that time is of; 0: none yet
    double ask_ms_ = 0.0, prev_ask_ms_ = 0.0;        // what one guess (or block) takes
    long long asked_at_ = 0, prev_asked_at_ = 0;
    bool measured_ = false;                          // some round's time is known: asking can be weighed against it
    // online per-position calibration for AngelSpec D-cut
    double pred_sum_[kMaxD] = {};
    double acc_sum_[kMaxD] = {};
    float last_p_[kMaxD] = {};
    int last_n_ = 0;
    // of the round
    bool blocks_ = false;
    bool at_once_ = false;
    int asked_ = 0;
    double round_ask_ms_ = 0.0;
    double one_ = 1.0, more_ = kUnmeasured, sure_ = 1.0, tokens_ = 1.0;
};

}  // namespace strata::poly

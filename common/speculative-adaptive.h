#pragma once

#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <cstdint>

// EMA draft-length controller (draft-mtp-adaptive with --spec-adaptive-mode ema).
//
// Tracks an exponential moving average of accepted tokens per draft and sizes the
// next draft at round(ema), clamped to [n_min, n_max]. A full accept is a censored
// observation (only a lower bound), so it probes the EMA upward by a fixed step
// instead of averaging it in; a partial accept is exact and is averaged.
struct common_speculative_adaptive_ema {
    static constexpr float alpha = 0.25f; // ~4-round memory
    static constexpr float probe = 1.0f;  // additive growth on a full accept
    static constexpr float init  = 2.0f;  // start optimistic

    float acc_ema     = init;
    int   n_last_draft = 0;

    void reset() {
        acc_ema      = init;
        n_last_draft = 0;
    }

    // draft length for this round
    int next_depth(int n_max, int n_min) {
        const int cap   = std::max(1, n_max);
        const int floor = std::max(1, n_min);
        const int want  = (int) std::lround(acc_ema);
        const int n     = std::max(floor, std::min(cap, want));
        acc_ema      = std::min(acc_ema, (float) cap); // do not let the probe run away
        n_last_draft = n;
        return n;
    }

    void update(int n_accepted) {
        if (n_last_draft > 0 && n_accepted >= n_last_draft) {
            acc_ema += probe;
        } else {
            acc_ema = (1.0f - alpha) * acc_ema + alpha * (float) n_accepted;
        }
        n_last_draft = 0;
    }
};

// Adaptive draft depth controller for MTP speculative decoding (draft-mtp-adaptive).
//
// Hysteresis state machine with a climb counter and a weighted drop-pressure
// accumulator. The depth N climbs one step after N_CLIMB(N) consecutive verifies
// that accepted every drafted token. The climb cost is low at the floor and at
// depth, high in the middle: 2 at depth 1, 4 at depth 2, 6 at depth 3, then
// 5/4/3/2 from depth 4 upward. Getting from the floor to depth 3 needs only 6
// full accepts, but pushing past 3 (where prose acceptance collapses) costs 6
// full accepts of 3-token drafts, which predictable content clears quickly and
// marginal content never does. Any miss adds (n_draft - n_accepted) to a
// drop-pressure accumulator; when it reaches depth * 5 the depth drops one step
// and the pressure resets. A near miss (n_draft-1) adds 1, a total miss adds
// n_draft, so high depths fall quickly while low depths hold. The drop budget
// scales with depth but never drops below 20, so shallow depths shed bad content
// quickly without collapsing to the floor on a few bad rounds; deep depths hold
// a little longer. At the floor no pressure accumulates at all. The depth starts
// at the floor max(1, --spec-draft-n-min-adaptive) and stays in
// [floor, n_max]; --spec-draft-n-max bounds the upper end of the adaptive
// range.
struct common_speculative_adaptive {
    int n_cur   = 0; // current adaptive draft depth N
    int n_climb = 0; // consecutive verifies that accepted every drafted token
    int n_drop  = 0; // accumulated drop pressure: sum of (n_draft - n_accepted)

    // consecutive full accepts needed to climb one step from depth N; low at the
    // floor and at depth, high in the middle where acceptance is marginal
    static int climb_threshold(int depth) {
        switch (depth) {
            case 1: return 2;
            case 2: return 4;
            case 3: return 6;
            case 4: return 5;
            case 5: return 4;
            case 6: return 3;
            default: return 2; // depth >= 7
        }
    }

    // accumulated (n_draft - n_accepted) needed to drop one step from depth N;
    // scaled by depth, with a floor so shallow depths do not collapse too fast
    static int drop_pressure(int depth) {
        return std::max(depth * 5, 20);
    }

    // reset to the floor max(1, n_min_adaptive), bounded by the ceiling n_max;
    // the controller climbs from there once acceptance feedback arrives
    void reset(int n_max, int n_min_adaptive) {
        const int cap   = std::max(1, n_max);
        const int floor = std::max(1, n_min_adaptive);

        n_cur   = std::min(floor, cap);
        n_climb = 0;
        n_drop  = 0;
    }

    // feed one verification result: n_draft is the number of tokens this
    // implementation drafted, n_accepted the number the target accepted
    void update(int n_draft, int n_accepted, int n_max, int n_min_adaptive) {
        if (n_draft <= 0) {
            return;
        }

        const int cap   = std::max(1, n_max);
        const int floor = std::max(1, n_min_adaptive);

        if (n_accepted == n_draft) {
            n_drop = 0;

            // full acceptance: reset the drop pressure, accumulate the climb streak
            if (n_cur < cap && ++n_climb >= climb_threshold(n_cur)) {
                n_cur++;
                n_climb = 0;
            }
        } else {
            n_climb = 0;

            // any miss adds (n_draft - n_accepted) to the drop pressure; drop one
            // step when the accumulated pressure reaches the depth-scaled budget
            if (n_cur > floor) {
                n_drop += n_draft - n_accepted;
                if (n_drop >= drop_pressure(n_cur)) {
                    n_cur--;
                    n_drop = 0;
                }
            }
        }
    }
};

// Throughput-optimizing draft depth controller (draft-mtp-adaptive with
// --spec-adaptive-mode tps).
//
// Instead of hand-tuned climb/drop thresholds, it models tokens/second directly
// and picks the depth that maximizes it:
//
//   rate(N) = E(N) / T(N)
//
// E(N) is the expected tokens committed per round with depth N: the bonus token
// plus the expected accepted prefix, 1 + sum_{j=1..N} prod_{i<=j} q[i], where
// q[j] is the conditional probability that draft position j is accepted given
// every position before it was. q[] is estimated from decayed accept/try counts
// (fast decay: it tracks the content), with q[j-1] as the prior for q[j] so
// untried depths are neither free nor forbidden.
//
// T(n) is the measured wall time of a full round (draft + verify + sampling +
// server overhead, start of one draft() to the start of the next) when n tokens
// were drafted. It blends a per-n decayed mean with a decayed weighted linear fit
// over all n (slow decay: it tracks the hardware), so unmeasured depths get an
// extrapolated cost. The slope is what the hand-tuned controller cannot see: ~0
// for a dense model resident on GPU, large for MoE with CPU-offloaded experts,
// where every extra verified token routes to more experts.
//
// Every EXPLORE_EVERY rounds it drafts PROBE_LEN rounds one step above or below
// the current best (alternating) so the neighbors of the optimum keep fresh
// timing and acceptance samples. The depth stays in [max(1, n_min_adaptive), n_max].
//
// The depth moves at most one step per round toward the best estimate: the rate
// curve is flat near the optimum, so a multi-step jump is almost always driven by
// a thinly sampled estimate, and every depth change costs a graph re-warm. A
// neighbor that is well sampled and clearly worse (PROBE_SKIP_BELOW) is only
// probed on every PROBE_SKIP_EVERY-th opportunity.
//
// Timing is only recorded once a depth has been held for SETTLE_ROUNDS rounds.
// A new depth is a new verify batch shape, and the first rounds at a shape pay
// for CUDA graph warmup (run uncaptured) and capture; the switch back pays it
// again. With single-round probes, every sample of a neighbor depth carried that
// penalty, the neighbor always measured slower than it is, and the controller
// never left the depth it started probing from.
struct common_speculative_adaptive_tps {
    static constexpr int   N_DEPTH_MAX   = 32;     // hard cap on tracked depth
    static constexpr int   ACC_WINDOW    = 50;     // acceptance history ~50 rounds (~150 tokens); env LLAMA_SPEC_TPS_ACC_WINDOW
    static constexpr float TIME_DECAY    = 0.995f; // timing history ~200 rounds
    static constexpr float ACC_PRIOR_W   = 2.0f;   // pseudo-count weight of the q[j] prior
    static constexpr float ACC_PRIOR_Q1  = 0.7f;   // prior for q[1] before any accept feedback
    static constexpr float TIME_PRIOR_W  = 3.0f;   // pseudo-count weight of the fit in a depth's own offset
    static constexpr float SLOPE_PRIOR   = 0.10f;  // per-token cost as a fraction of T, until two depths are measured
    static constexpr float MARGIN_UP     = 1.04f;  // a deeper depth must beat the current one by 4% ...
    static constexpr float MARGIN_DOWN   = 1.01f;  // ... a shallower one by only 1%: near a tie, less verify work is the safer bet
    static constexpr int   MIN_DWELL     = 32;     // rounds to hold a depth after a change before moving again; env LLAMA_SPEC_TPS_MIN_DWELL
    static constexpr float OUTLIER_CLIP  = 4.0f;   // clip samples above 4x the current estimate
    static constexpr int   EXPLORE_EVERY = 96;     // probe a neighbor depth every N rounds ...
    static constexpr int   BACKOFF_MAX   = 2;      // ... stretched up to 4x while probes confirm n_cur
    static constexpr int   PROBE_LEN     = 4;      // rounds per probe (the first SETTLE_ROUNDS are not timed)
    static constexpr int   SETTLE_ROUNDS = 2;      // rounds after a depth change whose time is discarded
    static constexpr float PROBE_SKIP_BELOW = 0.90f; // a neighbor below 90% of the current rate is "clearly worse"
    static constexpr float PROBE_SKIP_MIN_W = 3.0f;  // ... once it has this many (decayed) timing samples
    static constexpr int   PROBE_SKIP_EVERY = 4;     // ... and is then probed only every 4th opportunity
    static constexpr int   SHADOW_EVERY  = 8;      // draft one unverified extra token every N rounds (see observe_shadow)
    static constexpr double CTX_SCALE    = 1e-3;   // context enters the time fit in thousands of tokens

    int n_cur      = 1; // current best depth
    int n_rounds   = 0; // rounds since reset, drives exploration
    int explore_up = 1; // direction of the next probe (toggles)
    int probe_n    = 0; // depth of the running probe
    int probe_left = 0; // rounds of the running probe still to draft
    int last_req   = 0; // depth returned by the last next_depth() call
    int req_run    = 0; // consecutive next_depth() calls that returned last_req
    int n_skipped  = 0; // probe opportunities skipped for clearly worse neighbors
    int n_dwell    = 0; // rounds since the last depth change
    int n_since_explore = 0; // rounds since the last probe opportunity
    int backoff    = 0; // consecutive probes that did not move n_cur
    int n_cur_at_probe = 0; // n_cur when the last probe started
    double ctx_now = 0; // context length (scaled) of the latest timed round
    // tunables, from the env at reset(): a shorter acceptance window / dwell follows
    // content changes faster but reacts to more noise
    float acc_decay = 1.0f - 1.0f / ACC_WINDOW;
    int   min_dwell = MIN_DWELL;
    // stale-memory reset: after SHRINK_RUN verifies in a row with observed tokens below half of the
    // prediction, scale the acceptance counts by shrink (0 = off). env LLAMA_SPEC_TPS_SHRINK / _SHRINK_RUN
    float shrink      = 0.0f;
    int   shrink_run  = 4;
    int   miss_run    = 0;
    // sliding-window trigger: if shrink_window > 0, fire when shrink_run of the last shrink_window verifies missed
    int      shrink_window = 0;   // env LLAMA_SPEC_TPS_SHRINK_WINDOW
    // miss test: 0 = observed below half of predicted (default); >0 = depth-aware, observed below
    // predicted - miss_c*sqrt(n_draft), only when predicted >= miss_min. env LLAMA_SPEC_TPS_MISS_C / _MISS_MIN
    float miss_c   = 0.0f;
    float miss_min = 2.0f;
    unsigned miss_hist     = 0;   // bit i = miss i verifies ago
    int   n_shrinks   = 0;
    // probe cadence and backoff cap; env LLAMA_SPEC_TPS_EXPLORE_EVERY / LLAMA_SPEC_TPS_BACKOFF_MAX
    int explore_base = EXPLORE_EVERY;
    // largest depth change in one step; env LLAMA_SPEC_TPS_MAX_STEP (default 1). Jumps past one step
    // need the target depth to have PROBE_SKIP_MIN_W timing samples, so an untested depth is never jumped to
    int max_step = 1;
    int backoff_max  = BACKOFF_MAX;

    // acceptance: decayed counts for draft position j (1-based)
    float acc_hit[N_DEPTH_MAX + 1] = {};
    float acc_try[N_DEPTH_MAX + 1] = {};

    // timing: per-depth decayed sums of round time (y, microseconds) and context
    // (c, scaled). Depth and context are confounded within a request (shallow depths
    // get measured early, deep ones late), so the context slope is estimated only
    // from variation WITHIN each depth, and the depth trend only across depth means
    // shifted to the current context.
    float  t_w [N_DEPTH_MAX + 1] = {};
    double t_c [N_DEPTH_MAX + 1] = {};
    double t_y [N_DEPTH_MAX + 1] = {};
    double t_cc[N_DEPTH_MAX + 1] = {};
    double t_cy[N_DEPTH_MAX + 1] = {};

    static int clamp_cap(int n_max) {
        return std::min(std::max(1, n_max), N_DEPTH_MAX);
    }

    static int clamp_floor(int n_max, int n_min_adaptive) {
        return std::min(std::max(1, n_min_adaptive), clamp_cap(n_max));
    }

    // full reset, including the timing model; cold start at the floor
    void reset(int n_max, int n_min_adaptive) {
        *this = common_speculative_adaptive_tps();
        n_cur = clamp_floor(n_max, n_min_adaptive);
        auto env_int = [](const char * name, int def, int lo, int hi) {
            const char * e = std::getenv(name);
            return e ? std::min(std::max(std::atoi(e), lo), hi) : def;
        };
        acc_decay = 1.0f - 1.0f / (float) env_int("LLAMA_SPEC_TPS_ACC_WINDOW", ACC_WINDOW, 2, 10000);
        min_dwell = env_int("LLAMA_SPEC_TPS_MIN_DWELL", MIN_DWELL, 1, 10000);
        if (const char * e = std::getenv("LLAMA_SPEC_TPS_SHRINK")) { shrink = (float) std::atof(e); }
        shrink_run = env_int("LLAMA_SPEC_TPS_SHRINK_RUN", 4, 1, 1000);
        shrink_window = env_int("LLAMA_SPEC_TPS_SHRINK_WINDOW", 0, 0, 64);
        if (const char * e = std::getenv("LLAMA_SPEC_TPS_MISS_C")) { miss_c = (float) std::atof(e); }
        if (const char * e = std::getenv("LLAMA_SPEC_TPS_MISS_MIN")) { miss_min = (float) std::atof(e); }
        explore_base = env_int("LLAMA_SPEC_TPS_EXPLORE_EVERY", EXPLORE_EVERY, 1, 100000);
        max_step     = env_int("LLAMA_SPEC_TPS_MAX_STEP", 1, 1, N_DEPTH_MAX);
        backoff_max  = env_int("LLAMA_SPEC_TPS_BACKOFF_MAX", BACKOFF_MAX, 0, 16);
    }

    // feed one verification result
    // returns true when this verify triggered a stale-memory shrink
    bool observe_accept(int n_draft, int n_accepted) {
        n_draft    = std::min(n_draft, N_DEPTH_MAX);
        n_accepted = std::min(n_accepted, n_draft);
        if (n_draft <= 0) {
            return false;
        }
        bool fired = false;

        // prediction for this verify, from the state before it is observed
        if (shrink > 0.0f) {
            const float pred = expected_tokens(n_draft);
            const float got = (float) (n_accepted + 1);
            const bool miss = miss_c > 0.0f
                ? (pred >= miss_min && got < pred - miss_c * std::sqrt((float) n_draft))
                : got < 0.5f * pred;
            bool trigger;
            if (shrink_window > 0) {
                const unsigned mask = (shrink_window >= 32) ? 0xffffffffu : ((1u << shrink_window) - 1u);
                miss_hist = ((miss_hist << 1) | (miss ? 1u : 0u)) & mask;
                trigger = __builtin_popcount(miss_hist) >= shrink_run;
                if (trigger) miss_hist = 0;
            } else {
                trigger = miss && ++miss_run >= shrink_run;
                if (!miss) miss_run = 0;
            }
            if (trigger) {
                for (int j = 1; j <= N_DEPTH_MAX; ++j) {
                    acc_hit[j] *= shrink;
                    acc_try[j] *= shrink;
                }
                miss_run = 0;
                n_dwell  = 0;
                ++n_shrinks;
                fired    = true;
            }
        }

        for (int j = 1; j <= N_DEPTH_MAX; ++j) {
            acc_hit[j] *= acc_decay;
            acc_try[j] *= acc_decay;
        }

        // positions 1..n_accepted were accepted; the first rejected position (if
        // any) is a failed try; positions past it were never judged
        for (int j = 1; j <= n_accepted; ++j) {
            acc_hit[j] += 1.0f;
            acc_try[j] += 1.0f;
        }
        if (n_accepted < n_draft) {
            acc_try[n_accepted + 1] += 1.0f;
        }
        return fired;
    }

    // an unverified extra draft token at position n_draft + 1, judged for free: when
    // all n_draft tokens were accepted, the target's bonus token is its pick for that
    // very position, so a match means a deeper verify would have accepted it too
    void observe_shadow(int n_draft, bool hit) {
        const int j = n_draft + 1;
        if (n_draft <= 0 || j > N_DEPTH_MAX) {
            return;
        }
        acc_hit[j] += hit ? 1.0f : 0.0f;
        acc_try[j] += 1.0f;
    }

    // should this round draft an unverified extra token (depth < cap only)
    bool want_shadow(int depth, int n_max) const {
        return depth < clamp_cap(n_max) && probe_left == 0 && n_rounds % SHADOW_EVERY == 0;
    }

    // feed the wall time of one full round in which n_draft tokens were drafted,
    // with n_ctx tokens in context
    void observe_time(int n_draft, float t_us, int n_ctx = 0) {
        if (n_draft < 0 || n_draft > N_DEPTH_MAX || !(t_us > 0.0f)) {
            return;
        }

        // the round being observed is the one started by the last next_depth() call;
        // right after a depth change it paid for a graph rebuild, not for depth
        if (req_run <= SETTLE_ROUNDS) {
            return;
        }

        const double c = n_ctx * CTX_SCALE;
        ctx_now = c;

        // one stall (another slot's prefill, a host hiccup) must not poison the model
        if (t_w[n_draft] >= 2.0f) {
            t_us = std::min(t_us, OUTLIER_CLIP * round_time(n_draft));
        }

        for (int n = 0; n <= N_DEPTH_MAX; ++n) {
            t_w [n] *= TIME_DECAY;
            t_c [n] *= TIME_DECAY;
            t_y [n] *= TIME_DECAY;
            t_cc[n] *= TIME_DECAY;
            t_cy[n] *= TIME_DECAY;
        }
        t_w [n_draft] += 1.0f;
        t_c [n_draft] += c;
        t_y [n_draft] += t_us;
        t_cc[n_draft] += c * c;
        t_cy[n_draft] += c * t_us;
    }

    bool has_time() const {
        for (int n = 0; n <= N_DEPTH_MAX; ++n) {
            if (t_w[n] > 0.0f) {
                return true;
            }
        }
        return false;
    }

    // expected tokens committed per round with depth n (includes the bonus token)
    float expected_tokens(int n) const {
        float e    = 1.0f;
        float prod = 1.0f;
        float q    = ACC_PRIOR_Q1;
        for (int j = 1; j <= std::min(n, N_DEPTH_MAX); ++j) {
            q     = (acc_hit[j] + ACC_PRIOR_W * q) / (acc_try[j] + ACC_PRIOR_W);
            prod *= q;
            e    += prod;
        }
        return e;
    }

    // context slope (us per scaled ctx unit), pooled from within-depth variation only
    double ctx_slope() const {
        double num = 0.0, den = 0.0;
        for (int n = 0; n <= N_DEPTH_MAX; ++n) {
            if (t_w[n] <= 0.0f) {
                continue;
            }
            num += t_cy[n] - t_c[n] * t_y[n] / t_w[n];
            den += t_cc[n] - t_c[n] * t_c[n] / t_w[n];
        }
        return den > 1e-6 ? std::max(num / den, 0.0) : 0.0;
    }

    // mean round time measured at depth n, shifted to the current context
    double depth_mean(int n, double slope) const {
        return t_y[n] / t_w[n] + slope * (ctx_now - t_c[n] / t_w[n]);
    }

    // weighted linear trend across the context-adjusted depth means; the slope falls
    // back to a prior until two depths are measured, and is never negative
    float fit_time(int n) const {
        const double slope = ctx_slope();
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int k = 0; k <= N_DEPTH_MAX; ++k) {
            if (t_w[k] <= 0.0f) {
                continue;
            }
            const double y = depth_mean(k, slope);
            sw  += t_w[k];
            sx  += t_w[k] * k;
            sy  += t_w[k] * y;
            sxx += t_w[k] * k * k;
            sxy += t_w[k] * k * y;
        }
        const double x_m = sx / sw;
        const double y_m = sy / sw;
        const double vxx = sxx / sw - x_m * x_m;

        double b = SLOPE_PRIOR * y_m;
        if (vxx > 0.01) {
            b = (sxy / sw - x_m * y_m) / vxx;
        }
        b = std::max(b, 0.0);

        return (float) std::max(y_m + b * (n - x_m), 0.05 * y_m);
    }

    // estimated round time for n drafted tokens at the current context: the depth's
    // own context-adjusted mean, shrunk toward the trend. A thinly sampled depth above
    // measured ones is also floored at the depth below it plus that depth's own step
    // cost: drafting more never costs less, and an anomalous low depth (e.g. a slow
    // 2-token verify path) must not make an unmeasured deeper depth look cheap.
    float round_time(int n) const {
        const float fit = fit_time(n);
        float t = fit;
        if (t_w[n] > 0.0f) {
            t = (float) ((t_w[n] * depth_mean(n, ctx_slope()) + TIME_PRIOR_W * fit) / (t_w[n] + TIME_PRIOR_W));
        }
        if (n >= 3 && t_w[n] < PROBE_SKIP_MIN_W && t_w[n - 1] >= PROBE_SKIP_MIN_W) {
            const float t1 = round_time(n - 1);
            const float t2 = round_time(n - 2);
            t = std::max(t, t1 + std::max(0.0f, t1 - t2));
        }
        return t;
    }

    float rate(int n) const {
        return expected_tokens(n) / round_time(n);
    }

    int explore_every() const {
        return explore_base << backoff;
    }

    // pick the depth for the next round
    int next_depth(int n_max, int n_min_adaptive) {
        // debug: LLAMA_SPEC_PIN_DEPTH=N pins the tps controller to depth N (buffers still sized by n_max)
        static const int pin = [] { const char * e = std::getenv("LLAMA_SPEC_PIN_DEPTH"); return e ? std::atoi(e) : 0; }();
        const int d = pin > 0 ? std::min(pin, n_max) : pick_depth(n_max, n_min_adaptive);
        if (pin > 0) {
            ++n_rounds; // keeps the shadow cadence running while pinned
        }
        req_run  = d == last_req ? req_run + 1 : 1;
        last_req = d;
        return d;
    }

    int pick_depth(int n_max, int n_min_adaptive) {
        const int cap   = clamp_cap(n_max);
        const int floor = clamp_floor(n_max, n_min_adaptive);

        n_cur = std::min(std::max(n_cur, floor), cap);

        if (probe_left > 0) {
            probe_left--;
            return std::min(std::max(probe_n, floor), cap);
        }

        ++n_rounds;

        if (!has_time()) {
            return n_cur;
        }

        // best depth with asymmetric hysteresis: going deeper must clearly pay,
        // going shallower only has to tie, since a tie at less verify work is the
        // safer bet when the estimates are within noise
        const float r_cur = rate(n_cur);
        int   best  = n_cur;
        float score = 1.0f;
        for (int n = floor; n <= cap; ++n) {
            if (n == n_cur) {
                continue;
            }
            const float rel = rate(n) / (r_cur * (n > n_cur ? MARGIN_UP : MARGIN_DOWN));
            if (rel > score) {
                best  = n;
                score = rel;
            }
        }
        // one step at a time toward the best depth, and not again until the new
        // depth has been held long enough for its estimate to mean something
        // one step at a time toward the best depth, and not again until the new
        // depth has been held long enough for its estimate to mean something
        if (++n_dwell >= min_dwell && best != n_cur) {
            const int dir  = (best > n_cur) - (best < n_cur);
            int       step = 1;
            if (max_step > 1 && t_w[best] >= PROBE_SKIP_MIN_W) {
                step = std::min(max_step, std::abs(best - n_cur));
            }
            n_cur  += dir * step;
            n_dwell = 0;
            if (n_cur_at_probe != 0) {
                backoff        = 0;
                n_cur_at_probe = 0;
            }
        }

        if (++n_since_explore >= explore_every() && cap > floor) {
            n_since_explore = 0;
            if (n_cur_at_probe != 0) {
                backoff = std::min(backoff + 1, backoff_max);
            }
            n_cur_at_probe = n_cur;

            explore_up = !explore_up;
            int probe = n_cur + (explore_up ? 1 : -1);
            if (probe > cap || probe < floor) {
                probe = n_cur + (explore_up ? -1 : 1);
            }

            const bool clearly_worse = t_w[probe] >= PROBE_SKIP_MIN_W &&
                                       rate(probe) < PROBE_SKIP_BELOW * rate(n_cur);
            if (clearly_worse && ++n_skipped % PROBE_SKIP_EVERY != 0) {
                return n_cur;
            }

            probe_n    = probe;
            probe_left = PROBE_LEN - 1;
            return probe;
        }

        return n_cur;
    }
};

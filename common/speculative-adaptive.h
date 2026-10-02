#pragma once

#include <algorithm>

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
    static constexpr float ACC_DECAY     = 0.98f;  // acceptance history ~50 rounds (~150 tokens)
    static constexpr float TIME_DECAY    = 0.995f; // timing history ~200 rounds
    static constexpr float ACC_PRIOR_W   = 2.0f;   // pseudo-count weight of the q[j] prior
    static constexpr float ACC_PRIOR_Q1  = 0.7f;   // prior for q[1] before any accept feedback
    static constexpr float TIME_PRIOR_W  = 3.0f;   // pseudo-count weight of the linear fit in T(n)
    static constexpr float SLOPE_PRIOR   = 0.10f;  // per-token cost as a fraction of T, until two depths are measured
    static constexpr float SWITCH_MARGIN = 1.01f;  // a new best must beat the current depth by 1%
    static constexpr float OUTLIER_CLIP  = 4.0f;   // clip samples above 4x the current estimate
    static constexpr int   EXPLORE_EVERY = 48;     // probe a neighbor depth every N rounds
    static constexpr int   PROBE_LEN     = 4;      // rounds per probe (the first SETTLE_ROUNDS are not timed)
    static constexpr int   SETTLE_ROUNDS = 2;      // rounds after a depth change whose time is discarded
    static constexpr float PROBE_SKIP_BELOW = 0.90f; // a neighbor below 90% of the current rate is "clearly worse"
    static constexpr float PROBE_SKIP_MIN_W = 3.0f;  // ... once it has this many (decayed) timing samples
    static constexpr int   PROBE_SKIP_EVERY = 4;     // ... and is then probed only every 4th opportunity

    int n_cur      = 1; // current best depth
    int n_rounds   = 0; // rounds since reset, drives exploration
    int explore_up = 1; // direction of the next probe (toggles)
    int probe_n    = 0; // depth of the running probe
    int probe_left = 0; // rounds of the running probe still to draft
    int last_req   = 0; // depth returned by the last next_depth() call
    int req_run    = 0; // consecutive next_depth() calls that returned last_req
    int n_skipped  = 0; // probe opportunities skipped for clearly worse neighbors

    // acceptance: decayed counts for draft position j (1-based)
    float acc_hit[N_DEPTH_MAX + 1] = {};
    float acc_try[N_DEPTH_MAX + 1] = {};

    // timing: decayed per-n sums of round time in microseconds (n = tokens drafted)
    float t_sum[N_DEPTH_MAX + 1] = {};
    float t_w  [N_DEPTH_MAX + 1] = {};

    // decayed weighted least-squares sums for T(n) ~ a + b*n
    double s_w = 0, s_x = 0, s_y = 0, s_xx = 0, s_xy = 0;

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
    }

    // feed one verification result
    void observe_accept(int n_draft, int n_accepted) {
        n_draft    = std::min(n_draft, N_DEPTH_MAX);
        n_accepted = std::min(n_accepted, n_draft);
        if (n_draft <= 0) {
            return;
        }

        for (int j = 1; j <= N_DEPTH_MAX; ++j) {
            acc_hit[j] *= ACC_DECAY;
            acc_try[j] *= ACC_DECAY;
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
    }

    // feed the wall time of one full round in which n_draft tokens were drafted
    void observe_time(int n_draft, float t_us) {
        if (n_draft < 0 || n_draft > N_DEPTH_MAX || !(t_us > 0.0f)) {
            return;
        }

        // the round being observed is the one started by the last next_depth() call;
        // right after a depth change it paid for CUDA graph warmup/capture, not for depth
        if (req_run <= SETTLE_ROUNDS) {
            return;
        }

        // one stall (another slot's prefill, a host hiccup) must not poison the model
        if (t_w[n_draft] >= 2.0f) {
            t_us = std::min(t_us, OUTLIER_CLIP * round_time(n_draft));
        }

        for (int n = 0; n <= N_DEPTH_MAX; ++n) {
            t_sum[n] *= TIME_DECAY;
            t_w[n]   *= TIME_DECAY;
        }
        t_sum[n_draft] += t_us;
        t_w[n_draft]   += 1.0f;

        s_w  = s_w  * TIME_DECAY + 1.0;
        s_x  = s_x  * TIME_DECAY + n_draft;
        s_y  = s_y  * TIME_DECAY + t_us;
        s_xx = s_xx * TIME_DECAY + (double) n_draft * n_draft;
        s_xy = s_xy * TIME_DECAY + (double) n_draft * t_us;
    }

    bool has_time() const {
        return s_w > 0.0;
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

    // linear fit of round time vs tokens drafted; the slope falls back to a prior
    // until at least two distinct depths are measured, and is never negative
    float fit_time(int n) const {
        const double y_mean = s_y / s_w;
        const double x_mean = s_x / s_w;
        const double var_x  = s_xx / s_w - x_mean * x_mean;

        double b = SLOPE_PRIOR * y_mean;
        if (var_x > 0.01) {
            b = (s_xy / s_w - x_mean * y_mean) / var_x;
        }
        b = std::max(b, 0.0);

        return (float) std::max(y_mean + b * (n - x_mean), 0.05 * y_mean);
    }

    // estimated round time for n drafted tokens: per-n mean shrunk toward the fit
    float round_time(int n) const {
        return (t_sum[n] + TIME_PRIOR_W * fit_time(n)) / (t_w[n] + TIME_PRIOR_W);
    }

    float rate(int n) const {
        return expected_tokens(n) / round_time(n);
    }

    // pick the depth for the next round
    int next_depth(int n_max, int n_min_adaptive) {
        const int d = pick_depth(n_max, n_min_adaptive);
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

        if (!has_time()) {
            return n_cur;
        }

        int   best      = n_cur;
        float best_rate = rate(n_cur) * SWITCH_MARGIN;
        for (int n = floor; n <= cap; ++n) {
            const float r = rate(n);
            if (r > best_rate) {
                best      = n;
                best_rate = r;
            }
        }
        // one step at a time toward the best depth
        n_cur += (best > n_cur) - (best < n_cur);

        if (++n_rounds % EXPLORE_EVERY == 0 && cap > floor) {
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

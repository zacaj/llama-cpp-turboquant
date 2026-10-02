#include "speculative-adaptive.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#undef NDEBUG

static void test_reset(void) {
    common_speculative_adaptive ctrl;

    // cold start at the floor max(1, n_min_adaptive)
    ctrl.reset(8, 1);
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_climb == 0);
    assert(ctrl.n_drop == 0);

    // the default adaptive floor of 3 starts the controller at depth 3
    ctrl.reset(8, 3);
    assert(ctrl.n_cur == 3);

    // the ceiling clamps the cold start to n_max
    ctrl.reset(1, 3);
    assert(ctrl.n_cur == 1);
}

static void test_climb(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1); // ceiling 8, cold start at the floor 1

    // depth 1 climbs after 2 consecutive full accepts
    ctrl.update(1, 1, 8, 1);
    assert(ctrl.n_cur == 1);
    ctrl.update(1, 1, 8, 1);
    assert(ctrl.n_cur == 2);

    // a miss resets the climb streak
    ctrl.update(2, 1, 8, 1); // near miss
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_climb == 0);

    // depth 2 climbs after 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(2, 2, 8, 1);
        assert(ctrl.n_cur == 2);
    }
    ctrl.update(2, 2, 8, 1);
    assert(ctrl.n_cur == 3);

    // depth 3 is the barrier: 6 consecutive full accepts to reach depth 4
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 3, 8, 1);
        assert(ctrl.n_cur == 3);
    }
    ctrl.update(3, 3, 8, 1);
    assert(ctrl.n_cur == 4);

    // a full accept of a draft truncated below the depth (e.g. clamped by the
    // server context bound) counts as a full accept, not as a miss
    ctrl.update(3, 3, 8, 1); // depth 4, only 3 tokens drafted, all accepted
    assert(ctrl.n_climb == 1);
    assert(ctrl.n_drop == 0);

    // depth 4-5 need 5 consecutive full accepts
    for (int i = 0; i < 4; ++i) {
        ctrl.update(4, 4, 8, 1);
    }
    assert(ctrl.n_cur == 5);

    // depth 5 needs 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(5, 5, 8, 1);
        assert(ctrl.n_cur == 5);
    }
    ctrl.update(5, 5, 8, 1);
    assert(ctrl.n_cur == 6);

    // depth 6 needs 3 consecutive full accepts
    for (int i = 0; i < 2; ++i) {
        ctrl.update(6, 6, 8, 1);
        assert(ctrl.n_cur == 6);
    }
    ctrl.update(6, 6, 8, 1);
    assert(ctrl.n_cur == 7);

    // depth 7+ needs 2 consecutive full accepts
    ctrl.update(7, 7, 8, 1);
    assert(ctrl.n_cur == 7);
    ctrl.update(7, 7, 8, 1);
    assert(ctrl.n_cur == 8);

    // the ceiling blocks further climbs
    for (int i = 0; i < 8; ++i) {
        ctrl.update(8, 8, 8, 1);
    }
    assert(ctrl.n_cur == 8);

    // no feedback for a zero-length draft
    ctrl.update(0, 0, 8, 1);
    assert(ctrl.n_cur == 8);
    assert(ctrl.n_climb == 0);
}

static void test_drop(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1); // cold start at the floor

    // at the floor no pressure accumulates at all
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0, 8, 1);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // climb to depth 3 (2 + 4 full accepts)
    for (int i = 0; i < 2; ++i) {
        ctrl.update(1, 1, 8, 1);
    }
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2, 8, 1);
    }
    assert(ctrl.n_cur == 3);

    // at depth 3 the drop budget is floored at 20: a total miss adds 3, so
    // 7 misses drop one step
    for (int i = 0; i < 6; ++i) {
        ctrl.update(3, 0, 8, 1);
        assert(ctrl.n_cur == 3);
    }
    assert(ctrl.n_drop == 18);
    ctrl.update(3, 0, 8, 1);
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // at depth 2 the budget is floored at 20: a near miss adds 1, so 20 near
    // misses drop one step (the depth-1 collapse needs real sustained failure)
    for (int i = 0; i < 19; ++i) {
        ctrl.update(2, 1, 8, 1);
        assert(ctrl.n_cur == 2);
    }
    assert(ctrl.n_drop == 19);
    ctrl.update(2, 1, 8, 1);
    assert(ctrl.n_cur == 1);

    // back at the floor, misses no longer accumulate pressure
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0, 8, 1);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // deep depths hold a little longer: at depth 5 the budget is 25, a total
    // miss adds 5, so 5 misses drop one step
    ctrl.reset(8, 1);
    ctrl.n_cur = 5; // simulate a controller that already climbed to 5
    for (int i = 0; i < 4; ++i) {
        ctrl.update(5, 0, 8, 1);
        assert(ctrl.n_cur == 5);
    }
    assert(ctrl.n_drop == 20);
    ctrl.update(5, 0, 8, 1); // 20 + 5 = 25 -> drop
    assert(ctrl.n_cur == 4);
    assert(ctrl.n_drop == 0);
}

static void test_full_accept_resets_pressure(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1);
    ctrl.n_cur = 3;

    // accumulate pressure, then a full accept wipes it out
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 1, 8, 1); // near miss: +2 pressure at depth 3
    }
    assert(ctrl.n_drop == 10);
    ctrl.update(3, 3, 8, 1);
    assert(ctrl.n_drop == 0);

    // the miss pressure uses the drafted count, not the depth: a truncated
    // draft (2 tokens at depth 3) with 1 accepted adds 1, not 2
    ctrl.update(2, 1, 8, 1);
    assert(ctrl.n_drop == 1);
}

static void test_floor(void) {
    common_speculative_adaptive ctrl;

    // with the floor at 2 the depth never drops below 2, no matter how bad
    // the content gets
    ctrl.reset(8, 2);
    for (int i = 0; i < 1000; ++i) {
        ctrl.update(2, 0, 8, 2);
    }
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // climbs still work from the floor
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2, 8, 2);
    }
    assert(ctrl.n_cur == 3);

    // and drops stop at the floor, not below it
    for (int i = 0; i < 100; ++i) {
        ctrl.update(3, 0, 8, 2);
    }
    assert(ctrl.n_cur == 2);
}

//
// throughput controller (--spec-adaptive-mode tps)
//

// deterministic uniform [0, 1)
static float tps_rand(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return (float) (state >> 8) / (float) (1u << 24);
}

// true tokens/s of depth n for a constant per-position acceptance q and round
// time t0 + t1*n (microseconds)
static float tps_true_rate(int n, float q, float t0, float t1) {
    float e = 1.0f, prod = 1.0f;
    for (int j = 1; j <= n; ++j) {
        prod *= q;
        e    += prod;
    }
    return e / (t0 + t1 * n);
}

// run the controller against a synthetic target for n_rounds; returns the depth
// it settled on (the exploit depth, not a probe)
// t_switch models CUDA graphs keyed by verify batch shape: the first round at a
// new depth runs uncaptured (+t_switch), the second one captures (+t_switch/2)
static int tps_simulate(common_speculative_adaptive_tps & ctrl, int n_rounds, int n_max, int n_min,
                        float q, float t0, float t1, uint32_t & rng, float t_switch = 0.0f) {
    int prev1 = -1, prev2 = -1;
    for (int r = 0; r < n_rounds; ++r) {
        const int d = ctrl.next_depth(n_max, n_min);
        assert(d >= std::max(1, n_min) && d <= n_max);

        int n_acc = 0;
        while (n_acc < d && tps_rand(rng) < q) {
            n_acc++;
        }
        ctrl.observe_accept(d, n_acc);

        // +-5% timing jitter
        const float jitter  = 0.95f + 0.1f * tps_rand(rng);
        const float penalty = d != prev1 ? t_switch : (prev1 != prev2 ? 0.5f * t_switch : 0.0f);
        ctrl.observe_time(d, (t0 + t1 * d) * jitter + penalty);
        prev2 = prev1;
        prev1 = d;
    }
    return ctrl.n_cur;
}

// the settled depth must be within 5% of the true optimum's tokens/s. The rate
// curve is flat near the optimum and q is estimated from ~50 rounds, so the
// controller may settle on a near-tie neighbor; a wrong regime is far below this.
static void tps_assert_near_optimal(int depth, int n_max, int n_min, float q, float t0, float t1) {
    float best = 0.0f;
    int   best_n = n_min;
    for (int n = std::max(1, n_min); n <= n_max; ++n) {
        if (tps_true_rate(n, q, t0, t1) > best) {
            best   = tps_true_rate(n, q, t0, t1);
            best_n = n;
        }
    }
    const float got = tps_true_rate(depth, q, t0, t1);
    printf("  q=%.2f t0=%.0f t1=%.0f: settled at %d (optimum %d), %.1f vs %.1f tok/s\n",
           q, t0, t1, depth, best_n, 1e6f * got, 1e6f * best);
    assert(got >= 0.95f * best);
}

static void test_tps_reset(void) {
    common_speculative_adaptive_tps ctrl;

    ctrl.reset(8, 1);
    assert(ctrl.n_cur == 1);
    assert(!ctrl.has_time());

    ctrl.reset(8, 3);
    assert(ctrl.n_cur == 3);

    // the ceiling clamps the cold start
    ctrl.reset(2, 3);
    assert(ctrl.n_cur == 2);

    // without timing it holds the start depth
    ctrl.reset(8, 2);
    assert(ctrl.next_depth(8, 2) == 2);
}

static void test_tps_expected_tokens(void) {
    common_speculative_adaptive_tps ctrl;
    ctrl.reset(8, 1);

    // depth 0 commits only the bonus token
    assert(ctrl.expected_tokens(0) == 1.0f);

    // E(N) is non-decreasing in N
    for (int n = 1; n <= 8; ++n) {
        assert(ctrl.expected_tokens(n) >= ctrl.expected_tokens(n - 1));
    }

    // always-accepted drafts push q toward 1: E(4) approaches 5
    for (int i = 0; i < 200; ++i) {
        ctrl.observe_accept(4, 4);
    }
    assert(ctrl.expected_tokens(4) > 4.8f);

    // always-rejected drafts push q[1] toward 0: E(4) approaches 1
    for (int i = 0; i < 200; ++i) {
        ctrl.observe_accept(4, 0);
    }
    assert(ctrl.expected_tokens(4) < 1.1f);
}

static void test_tps_converges(void) {
    uint32_t rng = 12345;

    // dense model on GPU: verify cost is nearly flat, high acceptance -> deep
    {
        common_speculative_adaptive_tps ctrl;
        ctrl.reset(8, 1);
        const int d = tps_simulate(ctrl, 2000, 8, 1, 0.85f, 10000.0f, 200.0f, rng);
        tps_assert_near_optimal(d, 8, 1, 0.85f, 10000.0f, 200.0f);
        assert(d >= 5);
    }

    // MoE with CPU-offloaded experts: every extra token is expensive -> shallow,
    // even though acceptance is just as high
    {
        common_speculative_adaptive_tps ctrl;
        ctrl.reset(8, 1);
        const int d = tps_simulate(ctrl, 2000, 8, 1, 0.85f, 10000.0f, 6000.0f, rng);
        tps_assert_near_optimal(d, 8, 1, 0.85f, 10000.0f, 6000.0f);
        assert(d <= 3);
    }

    // middle ground, cold-started at a non-trivial floor
    {
        common_speculative_adaptive_tps ctrl;
        ctrl.reset(8, 2);
        const int d = tps_simulate(ctrl, 2000, 8, 2, 0.7f, 10000.0f, 1500.0f, rng);
        tps_assert_near_optimal(d, 8, 2, 0.7f, 10000.0f, 1500.0f);
    }
}

static void test_tps_tracks_content(void) {
    uint32_t rng = 777;
    common_speculative_adaptive_tps ctrl;
    ctrl.reset(8, 1);

    // predictable content (code) settles deep
    const int d_hi = tps_simulate(ctrl, 1000, 8, 1, 0.92f, 10000.0f, 800.0f, rng);
    tps_assert_near_optimal(d_hi, 8, 1, 0.92f, 10000.0f, 800.0f);

    // prose on the same hardware: the timing model carries over, acceptance adapts
    // within a few hundred rounds and the depth falls
    const int d_lo = tps_simulate(ctrl, 300, 8, 1, 0.45f, 10000.0f, 800.0f, rng);
    tps_assert_near_optimal(d_lo, 8, 1, 0.45f, 10000.0f, 800.0f);
    assert(d_lo < d_hi);
}

// MoE-like cost with a large graph warmup penalty on every depth change, cold
// started at the cap. With single-round probes every sample of depth n_max-1
// carried the penalty and the controller stayed pinned at the cap.
static void test_tps_switch_penalty(void) {
    uint32_t rng = 2024;
    common_speculative_adaptive_tps ctrl;
    ctrl.reset(4, 4);

    // settle at the cap first: the floor pins it there
    tps_simulate(ctrl, 200, 4, 4, 0.55f, 18000.0f, 5000.0f, rng, 15000.0f);
    assert(ctrl.n_cur == 4);

    // open the range: it must find its way down despite the switch penalty
    const int d = tps_simulate(ctrl, 1500, 4, 1, 0.55f, 18000.0f, 5000.0f, rng, 15000.0f);
    tps_assert_near_optimal(d, 4, 1, 0.55f, 18000.0f, 5000.0f);
    assert(d <= 2);
}

// a depth change moves at most one step per round, even when the estimate for a
// far depth is much better
static void test_tps_single_step(void) {
    uint32_t rng = 5;
    common_speculative_adaptive_tps ctrl;
    ctrl.reset(8, 1);

    int prev = ctrl.n_cur;
    for (int r = 0; r < 500; ++r) {
        const int d = ctrl.next_depth(8, 1);
        assert(std::abs(ctrl.n_cur - prev) <= 1);
        prev = ctrl.n_cur;

        int n_acc = 0;
        while (n_acc < d && tps_rand(rng) < 0.9f) {
            n_acc++;
        }
        ctrl.observe_accept(d, n_acc);
        ctrl.observe_time(d, 10000.0f + 100.0f * d);
    }
    assert(ctrl.n_cur >= 7); // flat cost, high acceptance: it still gets deep
}

static void test_tps_outlier(void) {
    uint32_t rng = 42;
    common_speculative_adaptive_tps ctrl;
    ctrl.reset(8, 1);
    const int d = tps_simulate(ctrl, 1000, 8, 1, 0.85f, 10000.0f, 200.0f, rng);

    // one 10 s stall at the current depth is clipped and does not flip the choice
    ctrl.observe_time(d, 10e6f);
    assert(ctrl.round_time(d) < 2.0f * (10000.0f + 200.0f * d));
    assert(ctrl.next_depth(8, 1) >= d - 1);
    assert(ctrl.n_cur == d);
}

static void test_tps_explore_bounds(void) {
    uint32_t rng = 9;
    common_speculative_adaptive_tps ctrl;
    ctrl.reset(4, 4); // floor == cap: nowhere to explore

    for (int r = 0; r < 100; ++r) {
        const int d = ctrl.next_depth(4, 4);
        assert(d == 4);
        ctrl.observe_accept(d, (int) (tps_rand(rng) * 5));
        ctrl.observe_time(d, 10000.0f);
    }

    // with room to move, probes stay one step from the exploit depth and in range
    ctrl.reset(3, 1);
    for (int r = 0; r < 200; ++r) {
        const int d = ctrl.next_depth(3, 1);
        assert(d >= 1 && d <= 3);
        assert(std::abs(d - ctrl.n_cur) <= 1);
        ctrl.observe_accept(d, d);
        ctrl.observe_time(d, 10000.0f + 100.0f * d);
    }
}

int main(void) {
    test_reset();
    test_climb();
    test_drop();
    test_full_accept_resets_pressure();
    test_floor();

    test_tps_reset();
    test_tps_expected_tokens();
    test_tps_converges();
    test_tps_tracks_content();
    test_tps_switch_penalty();
    test_tps_single_step();
    test_tps_outlier();
    test_tps_explore_bounds();

    printf("test-speculative-adaptive: all tests OK\n\n");

    return 0;
}

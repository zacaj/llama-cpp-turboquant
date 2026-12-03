# 06 — Split-window pipelining (design, not implemented)

> **Status (hindsight, 2026-12-02): still design-only, nothing built, and its premise was never
> re-checked after [01](01-moe-cache-host-roundtrips.md) landed.** Treat the motivating numbers below
> as pre-fix. Before building this, re-measure whether CPU-miss expert time still stalls the GPU now
> that the lookup is device-side — the >64 µs gaps in [00-STATE](00-STATE.md) §4 (~1.1 ms/token,
> unlocalized, MoE resolve among the suspects) are where that evidence would come from.

Scope: hiding the CPU-miss expert time at decode/verify by splitting each verify window into two token groups,
the same way Strata does. Out of scope: cache policy (hit rate) and kernel fusion.

## Why

At temp 0.8 with MTP on, both engines spend about the same CPU time on missed experts: ~200 µs/layer for 4–5
experts, 9–10.5 ms per window. Strata hides it. Its window log reads `verify 26.6 (GPU-reach wait 15.3 + host 10.2)`.
llama serializes it: the merge waits ~5 ms/token, on top of ~18 ms/token of GPU work.

Strata (`verify.cpp:1460`) splits the window's tokens into groups A and B and runs:

```
pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
pre(l,g)  = hc_mix + mixer (GDN or attention) + hc_combine + hc_mix + router + doorbell ring
post(l,g) = shared expert + GPU experts + wait/merge CPU experts + hc_combine
```

The CPU computes A's missed experts while the GPU runs B's mixer, and vice versa. The doorbell rings right after
the router, before any other expert work.

## Proposal: two groups in one ggml graph

Keep a single ubatch and a single graph. Inside `qwen4exp::graph()`, when `n_tokens >= 2` and the MoE cache is on
(and an env gate, `LLAMA_MOE_SPLIT=1`, for A/B), carry two residual streams, `res_A` (the first ⌈n/2⌉ tokens)
and `res_B`, as views of the hc-wide residual. Each layer is built as `pre(l,A)`, `post(l-1,B)`, `pre(l,B)`,
`post(l,A)`. ggml executes nodes in insertion order on one stream, so the `ggml_build_forward_expand` order gives
the pipeline directly. The `moe_overlap` hook from 33eda4d5f already does this kind of ordering.

A and B are both one sequence (`n_seqs == 1`), so the split is along `n_seq_tokens`. Batched multi-seq ubatches
(parallel > 1) fall back to the unsplit path in v1.

### GDN (recurrent) layers

- **SSM state.** `build_recurrent_attn` currently reads the state via `build_rs` and writes the final state back
  to the cache. Split version: A runs the gated-delta op from the cached state and its output state stays as a
  tensor. B runs from A's output state, and only B's final state is stored. This needs a variant of
  `build_recurrent_attn` that returns the state tensor instead of storing it. The ordering is already sequential,
  since `pre(l,B)` comes after `pre(l,A)`.
- **Conv state.** `build_conv_state_at` concatenates the 3-column state with x, then stores the last 3 columns.
  For A, concat state with x_A and don't store. For B, take the last `K-1` columns of `concat(state, x_A)` as its
  state, concat with x_B, and store from that. The `rs_rows` gather cache stays shared.
- **Spec rollback.** If the recurrent cache keeps per-token intermediate states for draft rejection, both groups
  must still write all of them. I haven't checked how rollback is done here yet. It's the main unknown on the GDN
  side.

### Attention (QSA) layers

K/V for all tokens are written to the cache via set_rows. Simplest: A writes its K/V rows and attends using the
A rows of the mask. B writes its rows and attends using the B rows of the mask, which already allows A's
positions (causal). This needs views of `kq_mask` and of the set_rows index tensor per group, plus a node order
that puts A's write before B's read. kpool/QSA selection is per query row, so I expect it to split cleanly, but
that needs checking in `build_attn_qsa`.

### hc mixers, PLE, norms

These are per token, so each group gets column views. `build_hc_mix`/`build_hc_combine` take a residual tensor,
and calling them on views should work if they don't assume `n_tokens` from the ubatch (to verify).

### MoE cache

Two `build_moe_ffn` calls per layer, which means two lookups, two doorbells and two merges per layer. The pub
buffer, slots and CPU-miss scratch are per layer today, so they must become per (layer, group). That means 2× the
per-layer descriptor area, and host replay keys on (layer, group). The CPU pool already serves doorbells in
order, so A(l) gets computed while B's mixer runs on the GPU. The LRU and swaps don't change; replay just sees two
entries per layer.

### HIP graphs

Same single graph topology for a given window size, so capture should still work. The merge already spins on a
device-visible flag rather than a host sync, so splitting adds no host round trips.

## Costs and risks

- **Dense weights are read twice per layer.** That covers the mixer, shared expert, router, hc and the GPU-cached
  experts that both groups hit. At 2–5 tokens these matvecs are bandwidth-bound, so this is real extra GPU time.
  Strata pays it too and still comes out ahead. I'd measure it first by forcing the split with the CPU pool idle
  (100% hit via `LLAMA_MOE_CACHE_CPU_SHARE`-style forcing, or a tiny model), to get the pure overhead.
- **Kernel count roughly doubles for the per-layer ops** (+~1,000 launches per graph). Under HIP graphs that's
  mostly gap time (~2–4 µs each).
- **Expected win.** Up to ~5 ms/token hidden, set against the added GPU time. If the overhead is ≥3 ms/token it
  isn't worth it. Bar: p50 temp-0.8 median ≥ 80 (from ~74).
- **Exact text match is not required.** Splitting GDN over 2 vs 4 tokens may change float order. Correctness bar is
  KLD / top-token agreement vs unsplit staying at noise level, as in Strata.

## Gate

- Only windows of ≥2 tokens are split. 1-token decode is unsplit, since anyone after this level of speed runs MTP/DFlash.
- The gate should become dynamic: split when the expected hidden CPU time beats the measured split overhead.
  The inputs are already on the host: the CPU misses/layer from the last graphs (replay), the per-expert CPU cost,
  and the overhead per window size from step 1. Both graph shapes stay cached so HIP graphs survive switching.
  `LLAMA_MOE_SPLIT=0/1` stays as a force-off/force-on override for A/B.

## Plan

1. **Measure the overhead first** (decides everything else): implement the split for attention + GDN + MoE with one
   pub slot reused (CPU misses off), and compare GPU ms/window to unsplit at 100% hit, per window size 2–5.
2. If the overhead is small, make the pub per group and turn the CPU pool on. A/B on the temp-0.8 p50, plus a KLD check.
3. Dynamic gate from the step 1 numbers.
4. Check spec rollback and parallel > 1 fallback.

## Step 1 result (2026-11-28): not viable yet

`llama-bench -p N -n 0` with a temp patch (MoE cache via env, same tokens every rep so the cache is at steady
hits), 7900 XT, cache 11000, no context depth. ms per N-token graph, median after 5 warm-up reps:

| N | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| ms | 20.4 | 22.7 | 24.9 | 28.5 | 36.2 | 41.1 |

The fixed cost per graph is ~18 ms and each extra token adds ~2.6 ms. A split duplicates nearly all of that fixed
cost (it's the per-layer dense weight reads and launches, not the head), so the overhead estimate
2·T(N/2) − T(N) is 17 ms at N=4 and 14 ms at N=6. The CPU time it could hide is ~5 ms/token. Even with a generous
discount for the per-graph parts the in-graph split wouldn't duplicate, it loses by ~3×. A dynamic gate would
never fire.

Strata can afford the split because its per-group GPU pass is cheap: ~11.6 ms/token of GPU busy time against our
~18 ms fixed cost. The lever is the per-graph fixed cost ([02](02-kernel-count-fusion.md), [03](03-bf16-matvec.md)):
splitting becomes worth revisiting once T(1) is below ~8 ms.

## Follow-up (2026-11-28): where the per-pass cost goes

- Strata MTP trace (temp 0.8): ~78 windows, ~2,110 kernels and ~20.7 ms of kernel time per window. That's 2 group
  passes (90 `route` per window) plus the draft, so roughly 1,000 kernels and ≤10 ms per group pass. Our 4-token pass:
  2,416 kernels, 19.9 ms of kernel time, 29.5 ms wall. Strata's 1-token no-draft path is a different code path (1,818
  kernels) and isn't comparable.
- Per GDN layer at 4 tokens (47 kernels, ~411 µs): experts 137 µs (gate+up 92, down 45), qkv/z/out 85, hc down/up
  ×2 55, router 14, hc inject ×2 15, ~90 µs of small glue.
- Done: RDNA3 BF16 → MMVF up to 8 columns (`0ad948a88`, pp4 −1 ms). QFN's KLD sensitivity to summation order is
  ~0.017 (any change of ubatch size causes it), so that's the noise floor for kernel changes. Greedy text isn't
  reproducible run to run (CPU/GPU expert split), so use KLD.
- Tried and dropped:
  - Split-K MMVF for hc inject (4×10240): 7.6 → 6.9 µs, not worth the code.
  - Expert-grouped MMVQ MoE kernel: 3.7× slower.
  - MMQ for MoE at 2–8 tokens: slower.
- Why the experts resist: they are mixed IQ types (IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL, type 42). The IQ dot products
  are ALU-bound on grid decode: iq3_xxs runs ~490 GB/s from Infinity Cache against q4_0's ~1,190. ggml's MMVQ decodes
  each weight again for every token, so grouping only saves DRAM reads, which aren't the limit. A real fix needs
  per-type "decode once, dot many" dots, or repacking the cached experts into a cheaper-to-decode layout as Strata's
  pack appears to do.

## Corrections and results (2026-11-28, later)

- **The Strata comparison above was wrong.** Over the decode region of the Strata MTP trace (union of busy intervals,
  spin-wait kernels excluded), Strata is busy ~35 ms per window: two ~2-token group passes plus the draft, about
  19 ms of kernels per group pass. Our 4-token pass is ~18 ms busy, so Strata does about twice our GPU work per token.
  Same-type dense matvecs cost about the same in both engines. Its edge is hiding the CPU expert time, not a cheaper
  pass. The "revisit once T(1) < 8 ms" rule above doesn't hold.
- **Expert reuse inside a window is low** (`LLAMA_MOE_CACHE_TRACE`, real text): 2 tokens have 20 entries and 18.1
  distinct experts a layer (1.10×), 4 tokens have 40 and 25.9 (1.55×). A decode-once grouped MoE kernel can save at most
  ~35% of the expert decode at 4 tokens, about ≤1.9 ms of an ~18 ms pass.
- **Kernel-count fusion pays less than the trace suggests.** Under rocprof, a pp4 pass shows ~2,190 kernels with a
  uniform ~3.7 µs gap after each (~8.8 ms idle). We fused the hc read (norm, down, silu, up and gated mean in 2 split-K
  kernels instead of 4, KLD 0.014). The traced pass dropped 0.8 ms, but llama-bench without the profiler improved only
  ~0.1 ms (26.64 → 26.52 ms, 3 interleaved runs). So most of the traced per-kernel gap is profiler overhead. The patch
  isn't committed.
- **Gyro-M (TQ2_T, uniform experts):** it loads (PPL 3.226 vs Swift 3.23). It ran at 38.5 ms/token until the Hadamard
  transforms of host-resident experts were moved to the router's device (194 → 2 graph splits, now 23.8 ms). Its routed
  expert kernels cost the same as Swift's mixed IQ ones (5.56 vs 5.44 ms per 4-token pass), so the quant type isn't
  what limits MMVQ.

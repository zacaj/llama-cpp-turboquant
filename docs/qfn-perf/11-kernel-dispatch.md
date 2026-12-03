# 11 — The MTP gap is kernel dispatch, not host handoffs

Status: **measured** (2026-12-02). Refutes [07](07-spec-round-structure.md)'s premise and shelves
[10](10-device-resident-round.md)'s phase plan. Conclusions are summarised in
[00-STATE](00-STATE.md) — **that file wins if this one disagrees.**

Consolidated 2026-12-02 from a much longer working version. It originally carried three competing
cost models and two self-corrections; the superseded passes are listed in the appendix so the record
survives, but only the numbers in the body are live.

---

## The finding

The verify (`tgt_submit → tgt_synced`), per round, from `prof-mtp5` (68 rounds, 2.60 steps/round):

| | |
|---|---|
| wall | 33.4 ms |
| GPU busy | 24.3 ms |
| **GPU dead time between dispatches** | **9.5 ms** |
| dispatches (kernels + copies) | 2,721 |
| mean kernel | 8.3 µs |

The dead time is **not** a few host handoffs. It is **2,462 gaps of 2–5 µs, 9.07 ms in total**, one in
front of almost every kernel; gaps ≥ 50 µs add only 0.8 ms. These are graph-launched kernels (13.6
`hipGraphLaunch` per round produce ~2,500 of them), so it is per-dispatch cost *inside* the graph,
not launch-API overhead: **~3.4 µs of dead GPU per kernel, 41% on top of an 8.3 µs mean kernel.**

llama code-nt 84 tok/s vs Strata 109, at ~2.4 accepted tokens/round, is ~28.6 vs ~22 ms per round.
**The verify's 9.5 ms of dispatch dead time covers the entire gap.**

Whole-window cross-check (`LLAMA_Q8_1_PRODUCER_ROWS=8`, 3,062 ms, 150 tokens, 207,638 kernels,
51.2 tok/s profiled, 73 rounds): kernel busy 26.6 ms/round, memcopy not overlapped 1.5, GPU idle
13.8. Of 200,982 gaps totalling 1,009 ms, **188,169 are 2–4 µs and account for 68.5%**;
0.91 gaps per kernel at a 3.67 µs mean. Gaps > 64 µs are 1,090 of them, ~1.1 ms/token, host-side
(MoE resolve, sampling, spec bookkeeping) and **not addressed by any fusion work**.

### The draft is at parity, which is why 07/10's plan doesn't pay

Strata (`STRATA_DRAFT_TIMING=1` + `STRATA_MTP_PROFILE=1`, 600 rounds, 1.83 steps/round): draft wall
3.05 ms/round — round graph 1.36, steps 1.65 (**0.90 per step**), host gaps between graphs 0.011,
tail 0.025. Its step is dominated by one stage (`head gemv` 0.32 of 0.88 ms; everything else 11–72 µs).

llama: **draft step 1.39 ms wall, 0.68 ms GPU busy**, total 2.6 × 1.39 ≈ 3.6 ms against Strata's 3.05.
A draft step costs about the same on both engines.

**Phase A was built and is a null result.** Doc 10's device-side draft chain (doc 07's
`LLAMA_MTP_CHAIN` re-applied to `gsched`, plus `LLAMA_GRAPH_SLOTS_MTP=1` and
`LLAMA_MTP_GPU_EMBD=1`) is *correct* — greedy md5s and per-position acceptance identical — and
changes nothing: ms/round at `--spec-draft-p-min 0` 49.4/49.0 off vs 49.3/48.8 on (code),
45.4/45.2 vs 46.5/44.8 (prose); real tok/s equal or slightly worse, because the chain always drafts
`n_max` steps and applies `p_min` afterwards, losing early stopping. With the host out of the loop
the four queued steps still take ~4.2 ms of GPU time.

Two prerequisites it turned up, worth keeping for any future device-resident work:
- **one graph slot per chained step.** Plain reuse corrupts draft position 3+ (acceptance there drops
  0.11 → 0.02 while 1–2 look fine). Unexplained; probably doc 07's "greedy differed in 1 of 3 runs".
- **`tok_embd` on the device.** Without it each step takes a CPU split and a round trip (host step
  time 1.1 ms → 47 µs).

## Why 3.4 µs, and what it is made of

Synthetic graphs of N trivial kernels (`tandem-ports/bench/bench.hip.cpp`, `bench2.hip.cpp`,
gfx1100 / ROCm 10.2, median of 11–20 launches):

| | µs per kernel |
|---|---|
| empty kernel, serial chain (1 stream), HIP graph | **2.73** |
| the same, plain stream launches (no graph) | 2.95 |
| the same, 1 / 16 / 1024 workgroups per kernel | 2.73 / 2.67 / 2.73 |
| empty kernel, **independent** nodes (captured on 8 streams) | **0.94** |

- **Additive, not a floor on duration.** A kernel of duration D in a chain costs D + ~2.7 µs (an
  18.3 µs kernel measures 21.0 µs per step in a 1000-node chain).
- **Independent of kernel size**, and a HIP graph is only ~0.2 µs better than stream launches.
  **There is nothing to tune in the graph build.**
- **~0.9 µs is dispatch throughput; ~1.8 µs is serial dependency latency.** Independent nodes also
  overlap execution 2–4×.

This matches [02](02-kernel-count-fusion.md)'s cross-model constant of 3.5–3.7 µs per kernel, measured
a week earlier over four models. **Kernel count is the metric.**

### Ranked by dead time removed (verify, per round)

| kernel | n | busy ms | dead ms | µs each |
|---|---|---|---|---|
| `mul_mat_vec_f<bf16>` | 388 | 3.61 | 1.34 | 9.3 |
| `mul_mat_vec_q` | 318 | 5.93 | 1.12 | 18.6 |
| `quantize_q8_1` | 248 | 0.35 | 0.86 | 1.4 |
| `k_bin_bcast` | 134 | 0.26 | 0.47 | 1.9 |
| `dsv4_hc_pre_f32` | 96 | 0.23 | 0.33 | 2.4 |
| `rms_norm_f32<1024>` | 78 | 0.20 | 0.27 | 2.6 |
| `dsv4_hc_post_f32` | 74 | 0.18 | 0.26 | 2.5 |
| copies | 89 | 2.39 | 0.25 | 26.8 |
| `mul_mat_vec_q_moe` | 64 | 3.30 | 0.23 | 51.4 |
| 3 × `rms_norm_f32<32>` etc. | ~160 | 0.33 | 0.55 | ~2 |

**The kernels that cost the most dead time are the cheapest ones.** `quantize_q8_1`, `k_bin_bcast`,
`rms_norm` and `dsv4_hc_pre/post` together are 0.9 ms of work and 2.5 ms of dead time.

Per full pass, with per-launch duration against the 3.5 µs floor: `mul_mat_vec_f` 614 @ 10.20 µs,
`mul_mat_vec_q` 479 @ 19.91, `rms_norm_f32` 289 @ **2.73**, `quantize_q8_1` 251 @ **1.73**,
`k_bin_bcast` 179 @ **2.24**, `dsv4_hc_pre/_post` 132/97 @ **3.18/3.19**, `scale_f32` 66 @ **1.40**,
`fill_kernel` 48 @ **1.21**. **1,788 of 3,555 dispatches/pass run a kernel shorter than the dispatch
floor** — ~6.3 ms/pass of dead time buying ~4.3 ms of work. That is the one-line statement of why
Strata's ~25 fused stages/layer beats llama's ~55 kernels/layer.

## llama already fuses, better than 3:1 — which is why most levers are negative

Static dump (`LLAMA_GRAPH_STRUCT`, TEMP in `ggml-cuda.cu`, with one `FUSE <first-node> <skipped>`
record per dispatch): the verify graph is **6,775 graph nodes → 4,281 executed → 2,268 dispatches.**
The target decode graph is 4,285 nodes (~89/layer), of which **2,448 are trivial elementwise/norm
nodes**, against 2,632 actual kernels.

**This is the single most important structural fact in this doc.** It explains every negative result
below: the easy fusion is already done. Baseline llama fuses **45% of its bf16 matvecs with their
activation** (`unary_op_kernel` is only 1,081 per window because almost every activation rides inside
a matvec).

`rms_norm_f32`'s template is `<T, block_size, vpt, do_vec, do_multiply, do_add, do_scale, T_add>`:
the 289/pass split into `do_multiply` (114.8 + 65.3 + 39.0), `do_scale` (70.3), plus
`dsv4_hc_post_rms_norm_mul_f32` (31.5) and `rms_norm_scale_pair_f32` (9.9) — **~100% already carry
their consumer.** Counting norms as fusion candidates is phantom headroom.

`LLAMA_UNFUSED_LOG=1` (TEMP, names every ADD/MUL/SCALE node no fusion claimed) gives the real list.
Exactly three patterns recur per layer:

| unfused node | /pass | what it is |
|---|---|---|
| `MUL ffn_shexp_gated <- MUL_MAT:ffn_shexp, UNARY:shared_expert_gate_sigmoid` | 49 | shared expert × sigmoid gate — a `post_mul` |
| `ADD ffn_out <- ADD:ffn_moe_out, MUL:ffn_shexp_gated` | 49 | shared-expert branch into the MoE output |
| `MUL gate <- UNARY:a_softplus, NONE:blk.N.ssm_a` | 36 | GDN `alpha_softplus * ssm_a` |

Everything else logged is a one-off `SCALE node_NNNN` from graph construction.
**134 nodes/round, ~0.47 ms/round.** `ggml_cuda_match_shared_expert` already folds the 6
up/gate/GLU nodes of both the routed and shared experts into one `mul_mat_vec_q_moe`; the first two
rows are the gating and add tail it stops short of.

## What landed: the q8_1 producer fusions, lifted off one row

`LLAMA_Q8_1_PRODUCER_ROWS=N` (default 1 = old behaviour), `ggml/src/ggml-cuda/ggml-cuda.cu`.

The fork already lets some producers write their output as `q8_1` into the MMVQ input cache, so the
matvec reading it needs no `quantize_q8_1` launch (`rms_norm`+`mul`, the SILU/SIGMOID/SOFTPLUS+`mul`
fusion, `dsv4_hc_pre`). All of it was gated on `ggml_nrows(t) == 1`, so **none of it fired in a
speculative verify batch** (~5 rows). The kernels were already row-aware (they index `q8[i/QK8_1]`
over the flat output); only the host guard blocked it, and the cache entry's registered size had to
grow by `nrows`.

| | base | ROWS=8 |
|---|---|---|
| `quantize_q8_1` per verify | 247.5 | **163.0** |
| dispatches per verify | 2,721 | 2,630 |
| GPU dead time | 9.48 ms | 9.17 ms |
| verify wall | 33.35 ms | 32.76 ms |

−84.5 dispatches × 3.4 µs = −0.29 ms, exactly the dead-time drop: **mechanism confirmed.** Greedy
output byte-identical.

**End-to-end it is below the noise floor**: ms/round 45.3 → 45.2 (code), 41.8 → 41.9 (prose);
tok/s 79.4 → 81.2 (code), 58.0 → 57.6 (prose), while draft acceptance wandered 0.61–0.77 between
arms. The profiler's verify wall is the only instrument that resolves a change this size.

The remaining 163 quantizes are **not** reachable the same way. **SWIGLU is already fused** — both
`ffn_swiglu` and `ffn_moe_swiglu` sit inside the shared-expert fusion, so no `GGML_OP_GLU` node ever
reaches `ggml_cuda_try_fuse` (verified with a diagnostic that printed nothing); a q8_1 path added to
`ggml_cuda_op_swiglu` is dead code, was written, measured as a no-op, and reverted. **The rest are
view-sourced**: `dsv4_hc_pre` → `hc_mixed` (492 matmuls, already fused) and `hc_norm`, which is a
**view** (193 matmuls) — a view has no producing kernel to fold a quantize into.

## Negative results

### Merged weights / multi-output GEMV: −4.4%

llama already implements the multi-output-GEMV idea as weight **pre-concatenation**: `create_merged`
(`src/models/qwen4exp.cpp`) looks for `hc_attn_down_inject`, `hc_ffn_down_inject`, `ssm_beta_alpha`,
`attn_qkv_gate` — one weight `[a | b]`, one matmul, two **views** of the result — and falls back to
separate weights when the GGUF has none. Upstream's converter writes them as of `2280f0fd1` (#31028);
the Swift IQ3_XXS pack predates it, so every pair fell back.

`merge-pairs.py` rewrites a GGUF with those pairs concatenated. Only pairs whose halves share a quant
type qualify (row concat is a byte concat): **141 of 192** — 48 `hc_attn`, 48 `hc_ffn`, 36 `ssm`, and
9 of 48 `attn_qkv|attn_gate` (GSQ-RCO gave the other 39 layers different types per half, and one
merged weight holds one type, `llama-quant.cpp:128`).

| kernels in window | base | 141 merges | hc-only (96) |
|---|---|---|---|
| **total** | **213,965** | 240,558 | **243,880** |
| bf16 matvecs | 35,858 | 25,534 | 29,644 |
| …of which **fused** (`has_fusion`) | **16,177** | 3,821 | 9,422 |
| `unary_op_kernel` | 1,081 | 19,805 | 15,516 |
| `unary_op_kernel_strided` | 0 | 13,272 | 10,752 |
| tok/s | 50.76 | 48.54 | 47.30 |

The merge removes matvecs as designed (−10,324) and **breaks 12,356 fusions**, materializing ~32,000
standalone unary kernels. The 5th `mul_mat_vec_f` template parameter is `has_fusion` (`mmvf.cu:16`);
merging flips it off, and because the operands are non-contiguous views the tail runs as
`unary_op_kernel_strided`. **The trade is ~1 matvec saved for ~3 elementwise kernels bought.**

The hc group — which looked fusion-safe, since the uniform `ggml_scale(1/hc)` applies before the
split — is the **worst** arm.

**Correctness note worth keeping:** a zero-merge pure copy reproduces the greedy oracle exactly
(`19eb5fc1 395a0e6f 4b828abf 9373bc44 4affc0cb 69488518`), so the rewriter is faithful; the merged
model diverges on all six. That is FP drift, not corruption — merging changes the matvec's row count
(48 → 96) and so its reduction order, and one ULP flips a near-tie greedy token. Prose stays coherent
and acceptance stays in band (0.72–0.76 code, 0.47 prose). **Greedy md5 is not a valid gate for a
change that alters kernel tiling.**

**Lesson for any multi-output GEMV here, hand-written included:** on this backend a matvec's value is
partly that its consumer folds into it. Strata's `bf16_gemv_fp32_mmvf_multi` wins because Strata
fuses the consumers into the multi-output GEMV as well; llama fuses per-matvec, so widening a matvec
forfeits its fusion. The llama-shaped version would be a **per-output-range**
`ggml_cuda_mm_fusion_args`, so a widened matvec keeps a separate fused activation per output slice.
Last item on any list, not the first.

Dispatch composition of the baseline window: **67.2% not a matmul**, 16.8% bf16 matvec (the only
class a multi-output GEMV could merge), 15.3% quantized matvec, 0.8% other. The quantized matvecs can
never share a weight here — GSQ-RCO gives the halves different types per layer. **Keep matvecs narrow
and fold *more* into them.**

### The upstream concurrent-stream planner does not fit QFN

ggml-cuda already has a fork/join concurrent-stream planner
(`ggml_backend_cuda_graph_optimize`, `ggml_cuda_stream_context::concurrent_events`, PR 16991). It is
**off by default** (`GGML_CUDA_GRAPH_OPT=1`) and, enabled as-is, changes nothing for QFN: same 2,630
dispatches, same 9.2 ms dead, one kernel stream. Three gates in the candidate search explain it:

| gate | upstream value | QFN |
|---|---|---|
| `strstr(root_node->name, "attn_norm")` — with its own `TODO: make this more generic` | attention norm only | the fork is `hc_mixed` |
| `min_fan_out` / `max_fan_out` | both exactly 3 (Q/K/V) | `hc_mixed` feeds ~10 matvecs |
| `ggml_nrows(node) <= 1` when counting fan-out, with `TODO: check why nrows > 1 fails` | one token | a verify batch is ~5 rows |

Relaxing the first two (TEMP, reverted) got it to **find 480 `hc_mixed` forks with fan-out 3–4** — and
then every one is rejected by `join_node_idx - fork_node_idx - 1 != total_branch_nodes`, i.e. **no
unrelated node may sit between fork and join**, which in QFN there always is. Pushed further it
segfaults: `nodes_per_branch` is built with `depends_on` (which follows view aliasing) while the
asserted `count` comes from a plain `src[i] == root` tally.

**Not a cheap win.** Serving QFN means owning three things in fragile upstream code. Worth it only if
the payoff is confirmed first — by hand-assigning streams for one layer's `hc_mixed` consumers and
measuring. **That experiment has never been run** and is the best remaining cheap probe.

### A wider draft window

Dispatch overhead is per *round*, and a wider verify costs compute but almost no extra dispatches, so
more accepted tokens per round would amortize it. Swept with `draftwidth.sh`:

| n-max / p-min | code tok/s | code accept | prose tok/s | prose accept |
|---|---|---|---|---|
| **4 / 0.5 (today)** | **81.03** | 0.738 | **58.35** | 0.475 |
| 6 / 0.3 | 70.50 | 0.541 | 45.02 | 0.258 |
| 8 / 0.5 | 51.79 | 0.564 | 49.09 | 0.373 |
| 8 / 0.2 | 36.95 | 0.436 | 21.36 | 0.135 |

Monotonically worse. The telling pair is 8/0.5 vs 4/0.5: same `p-min`, yet acceptance 0.738 → 0.564
and tok/s 81 → 52, so `p-min` is not truncating the chains — they really run longer and the extra
drafts are mostly wrong. **The MTP head degrades past ~2–3 tokens, so there is nothing to amortize
over.** Draft quality, not dispatch, binds round width.

### Programmatic dependent launch: unavailable on ROCm

Would have been the big one — it attacks the 1.79 µs dependency latency on every chain dispatch with
no restructuring. ggml compiles PDL only for `!GGML_USE_HIP` and `__CUDA_ARCH__ >= HOPPER`
(`common.cuh:121`). ROCm 10.2 declares `hipGraphDependencyTypeProgrammatic`,
`hipGraphKernelNodePortProgrammatic` and `hipTriggerProgrammaticLaunchCompletion()` for CUDA source
compatibility, but `hipGraphEdgeData` appears in exactly one API —
`hipStreamBeginCaptureToGraph` — where the header states the parameter *"is currently not supported
and has to be passed as nullptr"*. There is no `hipGraphAddDependencies_v2`. **A programmatic
dependency edge cannot be created on ROCm at all.** A runtime limitation, not a hardware one.

## The composite-kernel bound

`tools/disppairs.py` over the `LLAMA_GRAPH_STRUCT` dump. What is on the critical path (1,302
dispatches): `MUL_MAT` 253, `RMS_NORM+MUL` 145, `MUL_MAT+SCALE+UNARY` 97, `DSV4_HC_PRE` 96,
`SCALE+UNARY+SCALE+DSV4_HC_POST` 93, `ADD` 56, 48 each of the MoE router chain /
`MOE_CACHE_LOOKUP` / `MUL_MAT_ID(+GLU)` / `MOE_CACHE_MERGE` / the 10-ADD hc reduction,
`SSM_CONV+UNARY` 36.

Two bounds over the 1,301 critical-path edges:

- **strict** (producer feeds only this consumer, so one kernel swallows both with no DAG change):
  **275 edges**
- **relaxed** (consumer's only dep is the producer; the composite must also emit the producer's
  result for its other readers): **651 edges**

At 3.6 µs/kernel: **0.99 and 2.34 ms/round.** Beating that needs the `MUL_MAT` population itself to
shrink — a weight-layout change, and the merged-weight result says the obvious version is negative.

| composite | edges | ms | model files |
|---|---|---|---|
| hyper-connection + norm + low-rank pair (`DSV4_HC_PRE → MUL_MAT`, `RMS_NORM+MUL → MUL_MAT+SCALE+UNARY → MUL_MAT`, `…DSV4_HC_POST → RMS_NORM+MUL`) | ~381 | ~1.37 | **13** |
| GDN block (`CONCAT → SSM_CONV+UNARY → RMS_NORM+SCALE`, `GATED_DELTA_NET → RMS_NORM+MUL`, `MUL_MAT+VIEW+UNARY+MUL → MUL_MAT`) | ~144 | ~0.52 | **12** |
| MoE router (`MUL_MAT → SOFT_MAX+…+RESHAPE`) | 48 | ~0.17 | every MoE arch |

The hc composite is the largest and most shared, and its pieces are *already* custom ops
(`DSV4_HC_PRE`/`_POST`), so the work widens existing kernels rather than adding an op class. The MoE
router one is not worth it: the chain includes `ARGSORT` and `GET_ROWS`, complicated out of all
proportion to 0.17 ms.

## Almost none of this is QFN-specific

Model files in-tree sharing each component of QFN's critical path:

| component | files | which |
|---|---|---|
| **GDN / linear attention** (`ssm_beta`+`ssm_alpha`) | **12** | clef, bailingmoe3, clover-moe, glm5-next, kimi-linear, kimi-k3, kimi-k31, qwen35, qwen35moe, qwen3next, zonos3, qwen4exp |
| **Hyper-connections** (`dsv4_hc_pre/post`) | **13** | dflash, deepseek4, deepseek41, dspark, hy-v4, glm5-next, limite, kimi-k3, kimi-k31, metis16, zonos3, xing4-0, qwen4exp |
| **Gated shared expert** (`ffn_shexp_gated`/`ffn_out`) | **4** | clover-moe, qwen35moe, qwen3next, qwen4exp |
| PLE (ngram embeddings) | 2 | deepseek41, qwen4exp |

The 134-node fusion generalizes too: the shared-expert tail to 4 models, the GDN `a_softplus * ssm_a`
to 12. **Only PLE is narrow.**

**A likely upstream regression.** The converter writes merged tensors for **QWEN35** and **QWEN4EXP**
(`ATTN_QKV_GATE`, `SSM_BETA_ALPHA_CAT`, plus `HC_ATTN_DOWN_INJECT` for qwen4exp). Any fresh convert of
either arch therefore ships the configuration measured above at **−4.4% tok/s**, because the merge
forfeits `has_fusion`. Introduced by `2280f0fd1` (#31028). Worth an upstream issue.

Caveats: measured on ROCm/gfx1100 with one pack. The mechanism is arch-independent (the fusion matcher
is in shared `ggml-cuda.cu`, so CUDA loses `has_fusion` identically), but the magnitude scales with the
dispatch floor, and CUDA Hopper+ has PDL, which shrinks exactly the dependency-latency term.
**llama's dispatch-overhead problem is disproportionately a ROCm problem**, since the one hardware
mechanism built to fix it is unavailable here.

---

## Appendix: superseded passes, for the record

Three cost models were built here in sequence. Only the first and third agree, and the first was
already in [02](02-kernel-count-fusion.md) a week earlier.

| pass | model | answer | why it was wrong |
|---|---|---|---|
| 1 | per kernel, 3.4 µs | 9.5 ms/round | **correct** — matches 02's cross-model 3.5–3.7 µs |
| 2 | critical-path depth over **graph nodes** | 2,247 deep, 10.09 ms, 2 streams −1.51 ms | counts nodes llama's fusion collapses: **~2.5× too large** |
| 3 | critical-path depth over **dispatches** | 1,302 deep, 4.92 ms, 2 streams −0.83 ms | right unit, wrong metric: the cost is paid **per kernel executed**, not per level (0.91 gaps/kernel measured). **~2× too small** |

Two estimates were also published here that were never measured and are withdrawn:

- *"~2.8 ms of fusion headroom"* from summing `quantize_q8_1` + `rms_norm` + `k_bin_bcast`. Norms are
  ~100% already fused, so most of it was phantom. Real figure: **0.47 ms**.
- *"composite kernels take depth 1,302 → ~400 for ~3.5 ms"*. Invented. Real bound: **2.34 ms**.

And one baseline was taken wrong: the first dispatch census ran with `LLAMA_Q8_1_PRODUCER_ROWS` at its
default 1, i.e. with our own landed fix **off**, overstating `quantize_q8_1` at 360/pass instead of 251.

Finally, the whole-window figure of 13.0 ms/token of kernel busy is from a **profiled** run
(51.2 tok/s against 75.6–81.0 unprofiled on the same arm). Any "compute ceiling" derived from it is
inflated 20–35%. llama's kernel time is only ~20% above Strata's (README), so **kernel quality is not
the story.**

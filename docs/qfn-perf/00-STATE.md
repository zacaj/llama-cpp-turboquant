# 00 — STATE: the authoritative reference

**Read this before proposing, estimating or measuring anything in this directory.** Everything here is
measured. If new work disagrees with this file, the new work is wrong until proven otherwise — that
failure mode has already happened twice (see Traps 1 and 7).

Hardware for every number: 7900 XT (gfx1100, RDNA3, 20 GiB) + Core Ultra 265K + 128 GiB DDR5,
ROCm 10.2. Model `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` (177B MoE, 512 experts, top-8),
experts on the host with a VRAM expert cache in both engines.

---

## 1. The cost model (one model, authoritative)

**Back-to-back kernels on this GPU leave ~3.6 µs of dead GPU time between them, inside a HIP graph
or not. The cost is paid per kernel executed. Therefore the metric is KERNEL COUNT.**

- Measured 3.5–3.7 µs per kernel across **four different models** (02), and 3.4–3.67 µs in QFN's real
  graphs (11). Synthetic chain of empty kernels: **2.73 µs** per node (11); real graphs sit higher
  because of copies and real dependencies.
- **Additive, not a floor on duration.** A kernel of duration D in a chain costs D + ~2.7 µs.
- **Independent of kernel size** (1 → 1024 workgroups: identical) and of launch method (HIP graph is
  only ~0.2 µs better than stream launches). **There is nothing to tune in the graph build.**
- Decomposes into **0.94 µs dispatch throughput + 1.79 µs dependency latency**: the same nodes made
  independent retire every 0.94 µs, and also overlap execution 2–4×.
- **Removing a kernel saves ~3.6 µs plus its own runtime, whether or not it was on the critical path.**

**The model is validated end-to-end** (2026-12-02), by reading the merged-weight failure backwards as
a 26,593-kernel perturbation of a 150-token window:

| | |
|---|---|
| added kernels | 26,593 |
| added dead time | 98 ms → **3.69 µs per added kernel** |
| measured wall | 19.70 → 20.60 ms/token (**+0.90**) |
| predicted from dead time alone | +0.65 ms/token |
| residual | +0.25 ms/token = **1.40 µs runtime per added kernel** — and standalone unary kernels independently measure 1.4–2.2 µs |

So Δwall = Δdead + Δruntime closes to within measurement noise. **Dispatch count converts to
wall-clock at the predicted rate.** This is the only end-to-end confirmation we have, and it is why
the fusion program is worth believing: `LLAMA_Q8_1_PRODUCER_ROWS` was too small to resolve (−91
dispatches), but a 26,593-kernel change lands exactly where the model says.

**Practical rate for planning: ~4.5–4.7 µs per small kernel fused away** (3.69 µs dead + most of a
1.4–2.2 µs runtime that moves inside the host kernel). Earlier sections of
[11](11-kernel-dispatch.md) used 3.6 µs only and so **understate** the fusion levers by ~25%.

**Critical-path depth is not a cost model.** It was used as one twice in doc 11 and gave answers
2.5× and 2× wrong. Depth is useful only for bounding what *concurrency* could buy.

This is disproportionately a ROCm problem: the one hardware mechanism built to fix it (programmatic
dependent launch) is unavailable here, and is enabled on CUDA Hopper+.

## 2. Where the time goes

> **Current (2026-12-09).** MTP head-to-head (2026-12-06, profiled): llama 38.2 ms/round (55.8 t/s) vs Strata 28.5 ms
> (68.8 t/s), a 9.7 ms gap. See [12](12-moe-cache-misses-and-vram.md).
>
> **No-spec head-to-head (2026-12-09, profiled, 150-token decode, code-nt prompt):**
>
> | per token (÷150) | llama (41.6 t/s) | Strata (46.0 t/s) | gap |
> |---|---|---|---|
> | wall, profiled | 24.8 ms | 22.3 ms | 2.5 ms |
> | GPU busy (kernel compute) | 15.3 ms | 14.3 ms | 1.0 ms |
> | GPU idle total | 9.5 ms | 8.0 ms | 1.5 ms |
> | — gaps 0–10 µs (dispatch) | 7.2 ms | 7.4 ms | −0.2 ms |
> | — gaps 200–1000 µs (doorbells) | **1.2 ms** | **0.007 ms** | **1.2 ms** |
> | dispatches | 2,031 | 1,993 | 38 |
> | hipStreamSynchronize calls | 1,956 | 343 | — |
>
> The no-spec gap is: **~1.2 ms doorbell stalls + ~1.0 ms kernel efficiency + ~0.3 ms sync/copy overhead**.
> Dispatch count is nearly identical (2,031 vs 1,993/tok), so the gap is NOT dispatch count — it's the
> CPU-miss doorbells (1.2 ms/tok in llama, ~0 in Strata) and kernel quality (7%). Traces in
> `~/tmp/llama-ab/prof-{llama,strata}-nospec-1209/`.

**Headline, unprofiled, matched settings, median tok/s, draft acceptance in parens:**

2026-12-09 (after merge fusion commit `72e4eaa0b`; `cmp-*` runs in `bench/results.jsonl`):

| engine / mode | p50 (68K) | code-nt | prose-nt | result IDs |
|---|---|---|---|---|
| llama, no drafting | 38.6 | 45.3 | 48.6 | `20261209T154149`, `…4230`, `…4308` |
| **Strata, no drafting** | **47.8** | **52.0** | **54.8** | `20261209T154802`, `…4838`, `…4913` |
| llama, MTP | 59.8 (0.73) | 79.5 (0.75) | 58.0 (0.44) | `20261209T154535`, `…4559`, `…4631` |
| **Strata, MTP** | **95.0** (0.83) | **96.0** (0.70) | **74.6** (0.48) | `20261209T155128`, `…5147`, `…5213` |

2026-12-06 (`cmp-*` runs):

| engine / mode | p50 (68K) | code-nt | prose-nt | result IDs |
|---|---|---|---|---|
| llama, no drafting | 43.4 | 48.3 | 50.5 | `20261206T035019`, `…5058`, `…5135` |
| **Strata, no drafting** | **54.2** | **56.4** | **56.1** | `20261206T035636`, `…5709`, `…5742` |
| llama, MTP | 81.3 (0.91) | 80.2 (0.74) | 60.4 (0.46) | `20261206T035407`, `…5430`, `…5501` |
| **Strata, MTP** | **106.1** (0.72) | **101.9** (0.70) | **76.7** (0.49) | `20261206T035903`, `…5922`, `…5946` |
| **Strata, DFlash2** | **92.5** (0.82) | **120.4** (0.77) | **75.8** (0.68) | `20261206T040107`, `…0124`, `…0149` |

Earlier 2026-12-01 (`cmp-*` runs):

| engine / mode | p50 (68K) | code-nt | prose-nt | result IDs |
|---|---|---|---|---|
| llama, no drafting | 40.5 | 44.6 | 46.2 | `20261130T183535`, `…3617`, `…3657` |
| **Strata, no drafting** | **50.3** | **55.5** | **55.3** | `20261130T184213`, `…4247`, `…4321` |
| llama, MTP | 68.9 (0.85) | 75.6 (0.78) | 57.0 (0.47) | `20261130T183941`, `…4007`, `…4040` |
| **Strata, MTP** | **95.4** (0.87) | **97.0** (0.66) | **76.9** (0.53) | `20261130T184441`, `…4501`, `…4525` |

No-spec gap **~15%** (code 45 vs 52), MTP gap **~1.20–1.29×** (code 80 vs 96, prose 58 vs 75).
Draft acceptance is similar between engines (code: llama 0.75, Strata 0.70; prose: llama 0.44, Strata 0.48),
so the MTP gap follows directly from the per-round GPU efficiency gap, not from acceptance differences.

**Kernel counts** — the number that matters:

| | per token, no drafting | per MTP round |
|---|---|---|
| llama | ~3,230 | ~2,630 dispatches in the verify (+ ~3.6 draft/catch-up graphs) |
| **Strata** | **~1,990** | not measured (runs as a child of its python server) |

Static view of llama's verify graph: **6,775 graph nodes → 4,281 executed → 2,268 dispatches.**
llama's existing fusion already collapses better than 3:1, which is why most easy fusion wins are
gone.

**Half the dispatches are kernels too small to justify one.** Per pass, 1,788 of 3,555 run shorter
than the 3.5 µs floor — ~6.3 ms of dead time buying ~4.3 ms of work. That one line is why Strata's
~25 fused stages/layer beats llama's ~55 kernels/layer.

## 3. Decision ledger — every hypothesis tried

**Landed and helped:**

| change | gain | doc |
|---|---|---|
| MoE cache: device-side lookup, no host round trip per MoE layer | **~9 ms/token**; 23.3 → 40.5 tok/s no-draft | 01 |
| per-width graph slots (one scheduler per verify width), `0b0dc26b9`; opt-in `--graph-slots` since `cee858aeb` (reserved at init) | graph build 1.6 → 0.12 ms, +4–6% | 07 |
| prefill borrowing `--moe-borrow-ub 2048` with `-ub 4096`, `cee858aeb` | cold prefill **591–630 → 750–822 t/s (+27%)**, decode and hit rate unchanged, +160 MiB peak VRAM; late edit regresses (open) | 05 |
| async scheduler inputs + resident PLE | +3.5% | 09 |
| `LLAMA_Q8_1_PRODUCER_ROWS=8` (producer fusion for multi-row verify batches) | 248 → 163 quantizes/verify, −0.29 ms dead; code 75.6 → 81.0 | 11 |
| GDN_REPLAY port | −480 MiB VRAM, speed-neutral | 08 |
| **tail-aware checkpoint break** (mid-prompt breaks need a worthwhile batch; fine spacing only in the tail) | chunks **12 → 7**, cold prefill **699.6 → 868.8 t/s (+24.9%)**, with late-edit reuse, append reuse and both latencies unchanged — Pareto-dominant. `LLAMA_CKPT_BREAK_TAIL=0` gives 4 chunks / 1032.6 t/s (**1.485×**) for +3.2 s on a late edit | 05 |
| borrow 512 + QSA re-pool bound + cache 10,960 (MTP config): −280 MiB VRAM from the bound, +1.75 points of hit rate (90.5 → 92.25%), t/s +4–6% | 12 |
| auto-fill kept slot 0's pre-borrow 1630 MiB buffer (the re-reserve reused the scheduler, which never shrinks): `moe_cache_init` now drops it. Slot 0 1630 → 8–41 MiB, ~1.6 GiB idle VRAM freed, prefill 870–875 t/s unchanged (`code-25k`), decode within noise. **The cache is not yet resized to use it** | 12 |
| `GGML_OP_OFFLOAD_MIN_BATCH=100000` to remove the ~450 MiB offload floor of the compute buffer | cache +113–730 MiB, but `code-25k` prefill 873 → ~110 t/s. Rejected; borrow instead (`--moe-borrow-ub 31`) | 12 |

**Tried and did not work** — do not re-propose without new evidence:

| change | outcome | doc |
|---|---|---|
| **Merged weights / multi-output GEMV** | **−4.4%.** Widening a matvec forfeits `has_fusion`; ~1 matvec saved buys ~3 elementwise kernels | 11 |
| Device-side MTP draft chain (phase A, `LLAMA_MTP_CHAIN`) | **null, twice** (07 and 11). The draft is already at parity with Strata | 07, 11 |
| gsched executor | premise superseded: decode graph was already 2 splits | 09 |
| tandem.cpp ports 1–4 | no gain, not committed | 08 |
| Upstream concurrent-stream planner (`GGML_CUDA_GRAPH_OPT=1`) | no change as-is; relaxing its gates finds 480 forks and rejects every one; segfaults when pushed | 11 |
| Wider draft window (`n-max` 6/8) | monotonically worse; the MTP head degrades past ~2–3 tokens | 11 |
| Programmatic dependent launch (PDL) | **unavailable on ROCm** — `hipGraphEdgeData` is accepted by exactly one API and must be nullptr | 11 |
| `--backend-sampling` | within noise | 07 |
| `LLAMA_MTP_PIPELINE` | host time 1250 → 250 µs/step, tok/s unchanged | 07 |
| q8_1 path in `ggml_cuda_op_swiglu` | dead code — SWIGLU never reaches the fusion matcher | 11 |
| `--moe-cache-cpu-share` 0.95 | worse (30.4 vs 36.3 tok/s) | 05 |
| mmvq MUL_MAT_ID table 4 → 5 tokens | flat | 07 |
| **Expert upload overlap via a staging slab** (`LLAMA_EXPERT_OVERLAP=1`) | **+1.8%, noise.** Stream separation works, but the slab's D2D hand-off adds **193,003 `copyBuffer` kernels / 1,707 ms** — uploads are fragmented ~69 ranges per tensor by the MoE cache, so every gap becomes a kernel. Kept, default off | 05 |
| `LLAMA_EXPERT_UPLOAD_ALL` (skip the `ids` readback, upload every expert) | **−6.1%** at N=512 (checkpoints make chunks as small as 47 tokens, which select few experts); **−0.8%, noise** at N=4000. Removing the per-layer drain buys nothing | 05 |
| **Device-side MTP draft chain, re-tested 2026-12-06** on the cache-misses config (`LLAMA_MTP_CHAIN` + `LLAMA_GRAPH_SLOTS_MTP` + `LLAMA_MTP_GPU_EMBD`) | **−4%, greedy-identical.** The ≥200 µs gaps did not move: they are CPU-miss doorbells, not draft steps. Stash `8f792a3e8` kept | 12 |
| `--moe-borrow-ub 8` (cache +965 MiB) | faulted in the big slot until `734bd1541`; then neutral (hits +0.5 pts, short-turn prefill −13%, decode ~−3%). Keep 512 | 12 |
| swaps uploaded after the launch (`LLAMA_MOE_SWAPS_AFTER`) | neutral; reverted | 12 |
| HIP graph launch chunk size (`GGML_CUDA_GRAPH_CHUNK_SIZE` 512 / 0 / 2048) | no difference on the decode window; launches overlap GPU execution | 12 |
| **merge+weighted_reduction fusion** (`72e4eaa0b`) | **neutral** (65.35 vs 65.36 t/s). Removes 48 dispatches/round (moe_cache_merge into weighted_reduction) but the kernel time saved is within noise | — |

| **managed-memory KV (GGML_CUDA_KV_MANAGED)** | **6.4× slower** (4.4 vs 28 t/s at 2K ctx). hipMallocManaged + coarse-grain: every FA read goes over PCIe at scattered-read bandwidth, not bulk. hipMemPrefetchAsync is 8.4× slower than demand paging (driver page-migration overhead). Explicit double-buffered H2D copy (as in achyudh fork and Strata) is the only viable path | — |

Three landed, fourteen didn't. Each was a different hypothesis, not one relitigated.

**Prefill is not an overlap problem (2026-12-03).** Measured 33,443 ms = 15,956 compute + 10,188
expert H2D + 7,299 idle, all on one stream. Overlap is worth ~nothing (measured, see 05).

**But the gap is chunk count, not kernel efficiency.** An earlier version of this entry said "the
3.1× gap is in the kernels" — that was wrong, derived before the FLOP arithmetic was done. With
`n_embd` 2560, `n_ff_exp` 640, 10 of 512 experts, 48 layers, the expert FFN is 4.72 GFLOP/token =
**115.7 TFLOP** for 24,516 tokens. `mul_mat_q` does that in 5,671 ms = **~20.4 TFLOPS**, already near
the 7900 XT's ~25.7 TFLOPS fp32 vector peak (headroom is in the int8 matrix cores, maybe 1.5–2×).
Strata's *entire* 12,900 ms must cover the same 115.7 TFLOP, so its sustained rate is comparable —
its compute is **not** dramatically better.

Strata wins on passes over the expert set: it uses a 32768 prefill chunk, so a 24.5k prompt is **one**
pass (~28 GiB / 23 GB/s ≈ 1.2 s of H2D). We fragment into ~11 chunks (`--ctx-checkpoints 32` plus
`-ub 8192`, one chunk as small as 47 tokens) and **re-upload the whole expert set per chunk regardless
of chunk size**. Predicted wall with one chunk ≈ 25 s ≈ 980 t/s; independently corroborated by the
measured **ub 6144 / ckpt 0 = 1005.7 t/s vs ub 2048 / ckpt 32 = 654.6** (1.54×).

Ranked, with the evidence class of each:

| lever | worth | cost |
|---|---|---|
| fewer, larger chunks (deferred checkpoint break) | ~1.4×, **measured** | small, scoped (see 05) |
| `mul_mat_q` matrix-core utilization | 1.5–2×, **estimated from roofline** | large, kernel work |
| upload overlap / prefetch / buffering | 1.0×, **measured** | already spent, dead end |

Do the chunk fix first. `--ctx-checkpoints 0` is **not** the way to get it: 0% prompt reuse, 55×
regression on appended turns (240 ms → 13,192 ms). The fix must keep checkpoints and only defer the
batch break until the batch has accumulated a reasonable fraction of `n_ubatch`.

## 3a. Viability: is parity reachable at all?

The governing question (2026-12-02). Both halves have to land for this to be usable in the real world,
so either one failing sinks it.

**Decode: plausible, mechanism proven.** ~85% of the original gap is already closed
(no-draft 2.09× → 1.24×, MTP ~2.5× → 1.20×). The remaining ~5 ms/round is covered on paper by
~3.1 ms of fusion (651 edges @ 4.7 µs) plus ≤0.83 ms of concurrency, and the cost model that produces
those figures now predicts end-to-end wall-clock correctly (§1). What is *not* proven: that 651
fusions are achievable in practice, and that concurrency works at all on this backend — **the cheapest
decisive probe is hand-placing one 2-stream fork/join on a layer's `hc_mixed` consumers**, because it
tests the 1.79 µs dependency-latency term that no amount of fusion can touch.

**Prefill: VIABLE, measured 2026-12-02.** It was the last unprofiled area; one cold 9,356-token
prefill settled it ([05](05-expert-uploads-and-prefill.md)). Of 19,462 ms: **31% compute, 41% H2D
expert uploads with 0.1% overlap, 28% idle.** Causes, all confirmed:

- **363 of 512 experts uploaded per layer per ubatch** — at 2048 tokens × top-8 every expert is
  selected, so the cache thrashes completely. **At prefill the expert cache is the wrong structure by
  construction.**
- **12.6 GB/s effective** against 27–28.6 achievable, because of granularity: 87,199 copies, median
  51 µs each with a median **49.4 µs gap between them**. Launch-bound, not bandwidth-bound.
- **1,390 `hipStreamSynchronize`, ~5.8 per layer per ubatch — prefill never got
  [01](01-moe-cache-host-roundtrips.md)'s device-side lookup.** The round trip removed from decode is
  still here.

**That first read was partly wrong — see the corrections in [05](05-expert-uploads-and-prefill.md).**
In short: the bandwidth figure assumed the wrong copy size (~19 GB/s, not 12.6); the coalescing fix
was aimed at code prefill never executes (it runs `llama_context::sched_copy_experts`, which already
coalesces); and the 0.1%-overlap finding may be a rocprofv3 queue-interception artifact.

**What is established for prefill:**

| | |
|---|---|
| **`--ctx-checkpoints 0`** | **DO NOT USE.** +11.8% cold prefill but **disables prompt-cache reuse entirely**: an appended turn goes 240 ms → 13,192 ms (55×). Hybrid models need the snapshot to restore GDN recurrent state; prompt caching here *is* checkpoints. See 05 |
| each checkpoint break costs a full expert-set re-upload | the batch is truncated at user-message starts (`server-context.cpp:4505`) and every chunk re-uploads ~28 GiB regardless of size, so 17-token chunks are as expensive as full ones. Surgical fix (defer the break until the batch fills) is the live option |
| `-ub` 2048 → 4096, **cache unchanged**, production MTP config | **580.2 → 698.7 t/s, +20.4%** — no decode cost, but +818 MiB VRAM. **Superseded by borrowing** (`--moe-borrow-ub`, +160 MiB): see 05 |
| `-ub` 8192 | OOM in the MTP config. With the cache sacrificed (nospec, cache 2000) it peaks at **805.4 t/s**, and `-ub` 16384 is *worse* (755.7); 32768 OOMs at any cache size |
| expert cache size vs prefill | **irrelevant**: at fixed `-ub` 4096, cache 11000 = 724.8 vs cache 2000 = 760.4 t/s |
| Strata's `--prefill auto` on this card | **32768**-token chunks, afforded by borrowing the expert cache's VRAM. The 32k chunk is not worth copying (prompt buffers ~0.449 MiB/token, 32768 needs ~21.7 GiB, benefit saturates at 8192), but **the borrowing is**: built for the 4096 step, see 05 |
| …despite cutting net expert traffic ~3.3× | so **expert traffic is not the dominant term** |
| profiler cost on this arm | **−25%** (645.6 unprofiled vs 483.3 profiled) |
| prefill scales linearly in tokens | 481.7 t/s at 9.4K vs 483.3 at 23K profiled — so ~10K is a valid fast iteration size |

**Settled by profiling both arms (22,962-token cold prefill):**

| | ub 2048 / c12000 | ub 8192 / c6000 |
|---|---|---|
| profiled wall | 47,552 ms | 34,411 ms |
| kernels busy | 16,031 | **16,893** |
| H2D | 228,709 copies / 18,107 ms | 109,264 / **10,271 ms** |
| idle (neither) | 13,283 | 7,104 |
| **unprofiled wall** | **35,565** | **29,305** |
| profiled compute + copy | 34,267 | 27,304 |

**The zero-overlap finding is real, not a profiler artifact.** In both arms the unprofiled wall
matches profiled `compute + copy` within 4–7%. If copies overlapped compute, the wall would track
`max()`, not `sum()`. rocprofv3 adds idle, not serialization. *(This unprofiled-vs-profiled check is
the cheap general tool: it validates any profiled quantity by testing whether sum or max predicts
the wall — the prefill analogue of the 26,593-kernel perturbation in §1.)*

The bytes model was directionally right (H2D time halved) but cannot deliver 2×, because **compute is
the larger term**: 16.9 s of the 27.3 s accounted.

| | t/s | |
|---|---|---|
| baseline | 645.6 | |
| `-ub 8192` + smaller cache | **783.6** | **banked, no code** |
| + copy/compute overlap (double-buffering, doc 05's original proposal) | **~1,359** | 22,962 / 16.9 s — **the one remaining prefill lever**; design note in 05 |
| Strata | 1,690–1,950 | |

**Verdict: both halves are viable.** Prefill's route is ~2.1× from here to ~1.25–1.4× of Strata, by
one well-understood fix. The residual after that is prefill compute: `mul_mat_q` 5.6 s,
`flash_attn_ext` 2.5 s, `concat_state_update_f32` 1.33 s (3,267 µs/call — unexplained, worth a look),
`mm_ids_helper` 0.86 s.

## 4. Open, ranked by measured value

Against the ~7 ms/round MTP gap:

| lever | value | shared with | notes |
|---|---|---|---|
| **MoE cache misses on the CPU** (~229 µs per doorbell, ~3 ms/round of stalls) | the largest single MTP-gap item | MoE block fusion, cache hit rate, mid-size ubatches on the cache path | see 12 |
| **Overlap the miss uploads with the CPU doorbell work** (an in-graph upload stalls its layer; Strata's PCIe-read experts run beside the CPU work) | **probably small (0-4%); bounded by the shared 72 GB/s DRAM ceiling, see 13**: Strata's own calibration.py sweep (no spec, 3 short prompts, temp 0) peaks at a PCIe share of ~0.2 (50.0 t/s vs 47.8 all-CPU, 37.7 all-PCIe), but the same sweep on our `code` prompt (600 tokens, temp 0.8, 2026-12-11, 3 rounds) is flat from 0 to 0.55 (53-55 t/s) and only all-PCIe loses (46.2). Strata at share 0 is 54.4 t/s there vs our 42.5, with a 91% vs 85% VRAM hit rate: the engine gap is not the share. Ours (7 P-cores, `code` prompt, no spec, 2026-12-11 sweeps): all-CPU (`ADMIT=0`) 42.5 was best, `ADMIT` 2-8 worst (39-40), all-upload ~40.3 -- no interior optimum | MoE cache misses on the CPU, the cpu-share/admit settings | Measured: `ADMIT=2` uploads ~70 MiB/token in-graph (~2.4 ms at 28.6 GiB/s) and the CPU rows get ~28% slower (95 -> 122 us gate/up per doorbell, likely DRAM contention). Idea: read a rejected miss in place from the pinned expert (cold read, Strata's way) in the MoE MMVQ kernels, or issue the fill on a side stream so only the layers that need it wait. First step: microbench one MoE matmul reading host memory vs VRAM; build only if it streams near 28 GiB/s. Plan and the setting redesign: `docs/moe-cache-settings-plan.md` |
| **MoE block dispatch** (quantize + gate/up + down + merge/resolve per layer) | ~2.5–3.5 ms/round kernel + dispatch cost | MoE cache | scope on one layer at widths 1 and ~3 first. See 12 |
| **Composite per-stage kernels** | ~651 kernels/pass, **~2.3 ms/round** | hc 13 models, GDN 12 models | the ceiling for *any* producer-consumer collapsing. See §5 |
| Fuse the 134 unfused elementwise nodes | **0.47 ms/round** | shexp tail 4 models, GDN `a_softplus*ssm_a` 12 | cheap, upstreamable, uses machinery that already works |
| Hand-placed 2-stream fork/join | **≤0.83 ms/round**, uncertain | every model on ROCm | never tried. The depth-based bound may understate it under the count model |
| The >64 µs gaps | ~1.1 ms/token | — | 1,090/window, host-side (MoE resolve, sampling, spec bookkeeping). **Not localized** |
| ~~Size the MoE cache after the borrow-aware reserve~~ **done** | cache 12.7 → 14.3 GiB at 16K ctx (Strata 15.0); `code-25k` prefill unchanged, hit rate +4.5 points (noisy), decode within noise (44.6 vs 44.5 t/s). Not measured with an MTP draft | any model with `--moe-cache-mib -N` and borrowing | `66d7bf1e7`; see 12 "Open" item 1 for what is left (headroom with a draft) |
| **Dense-weight discrepancy**, ours 3,784 MiB vs Strata's 3,460 | ~324 MiB of cache | any | not investigated; see 12 "Open" item 2 |
| **KV streaming** (page KV between host pinned RAM and VRAM pool) | ~+2.4 t/s from cache gain (16K simulation: 93→99% hit, 10960→14051 MiB cache); ~15 ms/step copy overhead for 384 MiB streamed at PCIe 4.0. Net gain depends on overlap quality | any model at long context | see `docs/kv-streaming.md` (2026-12-14): phase 1 landed (pool + unpinned mirror, context capped, no streaming); phase 2 as sketched (gather whole prefix unhidden) is wrong for indexer models — the reference designs are Strata's in-graph residency-map/resolve (most proven), stew675's llama.cpp window+attendance-pool (unverified beyond 63k), achyudh's async page stream (simplest, no indexer awareness). Managed-memory shortcut ruled out (see ledger) |
| Prefill (3× slower than Strata) | 570 vs 1,690 t/s | any CPU-offloaded MoE | never profiled | 
| Upstream issue: merged-tensor regression | −4.4% for others | QWEN35, QWEN4EXP | converter emits them as of `2280f0fd1`; costs us nothing |

**Incremental levers total ~1.3 ms of the ~7 ms. Composites add ~2.3 ms.** The rest requires kernel
count roughly halved (2,844 → ~1,400/pass), which is Strata's whole design, not an increment.

## 5. The composite-kernel bound

Over the verify graph's 1,301 critical-path edges (`tools/disppairs.py`):

- **strict** (producer feeds only this consumer): **275 edges**
- **relaxed** (consumer's only dep is the producer; the composite must also emit the producer's
  result for its other readers): **651 edges**

At 3.6 µs/kernel that is 0.99 and **2.34 ms/round**. Beating it needs the `MUL_MAT` population
itself to shrink (253 of them sit on the critical path) — a weight-layout change, and the merged-weight
experiment says the obvious version of that is negative.

By structure:

| composite | edges | ms | model files |
|---|---|---|---|
| hyper-connection + norm + low-rank pair | ~381 | ~1.37 | **13** |
| GDN block | ~144 | ~0.52 | **12** |
| MoE router chain | 48 | ~0.17 | every MoE arch |

The hc composite is the largest and the most shared, and its pieces (`DSV4_HC_PRE`/`_POST`) are
*already* custom ops — so it widens existing kernels rather than adding an op class. **Almost nothing
here is QFN-specific; only PLE (2 files) is narrow.**

## 6. Traps — every one of these has already cost a wrong conclusion

1. **Use kernel count, not depth.** Depth-based estimates in doc 11 were 2.5× and 2× too large.
2. **Greedy md5 is not a valid gate** for any change that alters kernel tiling or reduction order —
   one ULP flips a near-tie token. The merged-weight run diverged on all six md5s while being correct.
   Use acceptance rate + coherence, or a tolerance comparison.
3. **Never use profiled wall-clock as a bound.** The profiler costs the MTP arm 20–35% (51.2 tok/s
   profiled vs 75.6–81.0 unprofiled on the same arm). A "compute ceiling" derived from a profiled run
   is inflated by that much.
4. **End-to-end tok/s cannot resolve changes under ~2%.** Draft acceptance wanders 0.61–0.77 between
   identical arms, which moves tok/s far more. Use dispatch count or the profiler's verify wall.
4b. **Prefill's noise floor is worse: ~5%.** A cold prefill is **one sample per server start** (the
   prefix cache makes a second run meaningless), so it cannot be averaged cheaply. Measured 761.6 and
   802.2 t/s for two runs of an *identical* arm. So any prefill change under ~10% must be judged on
   profiled kernel time, not wall-clock t/s — and A/B arms should be interleaved (0,1,0,1) so the
   spread is visible instead of assumed.
5. **Baselines must have committed features ON.** One census was taken with
   `LLAMA_Q8_1_PRODUCER_ROWS` at its default 1, i.e. with our own landed fix off, overstating
   `quantize_q8_1` by 44%.
6. **`LLAMA_SPEC_PHASES` timers average prefill iterations in**, which inflated doc 07's "target
   submit 3.7 ms" (really <1 ms). Gate to decode-only before using them.
7. **Read this file and 02 before building a cost model.** Doc 11 built one from scratch, contradicted
   02's week-old measured constant, then "corrected" itself back to it and presented that as a finding.
8. rocprofv3 timestamps are `CLOCK_MONOTONIC`, **not** `_RAW`. Using RAW puts the host side 0.63 s off.
9. Kernel *quality* is not the story: llama's total kernel time is only ~20% above Strata's
   (18.4 vs 15.2 ms/token). Do not go hunting for faster matvecs before the dispatch count is down.
10. **Measure variance before calling anything noise.** Prefill repeat samples land within **0.22%**
   within a session; the "~5% prefill noise floor" in trap 4b came from a first-run-after-build
   outlier. A 4.5% effect was nearly discarded as noise on that basis. Take 3 samples; treat the
   first run after a build as suspect.
11. **Do the arithmetic before the architecture.** Three wrong conclusions now trace to reasoning
   about ratios without multiplying anything out: two depth-based cost models in 11, and "the prefill
   gap is in the kernels" in 05 (the FLOP count showed `mul_mat_q` already at ~20.4 TFLOPS).
12. **If a knob's settings are dominated on *both* axes at once, it is two knobs.** Tail checkpoint
   spacing looked like a reuse/speed trade-off until every middle setting lost on both; reach and
   spacing were independent, and the rule's greedy left-to-right placement made finer spacing produce
   *worse* reuse. Also: report reuse **latency**, not reuse percentage - spacing 2048 improved the
   percentage while being 1.4 s slower on the same edit.
13. **VRAM "used" after a prefill is not the peak, and warmups touch state.** Backend pools, BLAS
   workspaces, graph instances and lazily created graph slots kept growing after load (290+ MiB at
   ub4096); measure with `~/tmp/llama-ab/vramgrow.sh` (after load / prefill / decode). The full-size
   warmup (`cee858aeb`) moves the growth to load (~35 MiB after). And the warmup's dummy inputs filled
   the MoE cache with junk experts and history, changing greedy output vs `--no-warmup` -
   `llama_moe_cache_reset()` after the warmups fixes it for target-only decoding. MTP greedy output
   still differs with/without warmup (some MTP-path state, unlocated; verification is exact, so only
   the verify widths and hence numerics change). Bench args need `--graph-slots` now (appended).
14. **Profiling llama at `perf_event_paranoid=2`:** hardware events are refused; use `-e cpu-clock:u` with
   `--call-graph dwarf,16384 --user-callchains` (kernel frames are refused otherwise). Attach to a host PID from the
   `sonic-f44` toolbox does not work; run the server as perf's child, and give it the host OpenSSL 4 libs
   (`~/tmp/llama-ab/hostssl`). See `perf-llama.sh`.
15. **With `xargs -0 -a ARGS llama-server ...`, a flag repeated in the args file overrides the one on the command line**
   (the file's arguments come last, so the last value wins). Put overrides into the args file; the first attempt at
   a borrow-512 test with a command-line flag silently ran at 2048.
16. **Compare hit rates in the same unit and window.** llama's lifetime 86% included warm-up and prefill; the
   per-request window figure is 90.5%. Strata's DONE line counts routed (token, expert) entries with the same meaning.
17. **Cache-size returns diminish.** Each +~300 MiB bought +1.5, then +0.3 points. Do not extrapolate a hit-rate gain
   from one step.
18. **Test a short follow-up after a long decode in the big slot.** Every benchmark so far sent either big prompts
   (always the big slot) or fully cached ones (always slot 0). The borrow-8 fault only appeared on a 23-token turn after
   a 2.3K prefill. Multi-turn is the realistic test for any slot or borrow change.
19. **A VRAM saving printed for one buffer is not proof it is the buffer you changed.** The re-pool bound reduced VRAM
   after load by 280 MiB while the logged slot-0 buffer stayed 994.94 MiB. Confirm the buffer before claiming it.

## 7. Tools

In `tools/`, all model-agnostic:

| tool | what |
|---|---|
| `decode_window.py PORT` | warms up, prints `WINDOW t0 t1` for a 150-token decode |
| `prefill_window.py PORT [prompt.json]` | **one cold** large prefill (prepends a nonce to defeat both engines' prefix caches), prints its window |
| `tandem-ports/bench/prof-prefill.sh TAG ARGSFILE` | rocprofv3 over one cold 68K prefill; traces to `~/tmp/prof-prefill/` |
| `kernel_summary.py OUT T0 T1` | kernel census, top kernels, memcpy, HIP API counts |
| `gpu_gaps.py` / `gaps2.py` | GPU idle-gap histograms (`gaps2` buckets by size, kernels + copies) |
| `decomp.py OUT T0 T1` | busy vs idle vs memcopy decomposition, top kernels by total time |
| `kernels_by_stream.py` | main model vs drafter (separate queues) |
| `dispdepth.py` | dispatch-level critical path + k-stream list schedule. **Depth only — not a cost model** |
| `disppairs.py` | what is on the critical path; strict/relaxed fusable adjacent pairs |
| `profile_model.sh`, `tandem-ports/bench/prof-mtp.sh` | profile a run over a decode window |
| `tandem-ports/bench/merge-pairs.py` | rewrite a GGUF with row-concatenated weight pairs |
| `tandem-ports/bench/draftwidth.sh` | sweep `--spec-draft-n-max` / `-p-min` |
| `tandem-ports/bench/bench.hip.cpp`, `bench2.hip.cpp` | the synthetic dispatch-cost benchmark |

Llama-side scripts live in `~/tmp/llama-ab/` (outside the repo), added 2026-12-06:

| script | what |
|---|---|
| `window-llama.sh TAG ARGS` | one unprofiled 150-token window; prints `WINDOW` and the request `MOE` cache stats |
| `perf-llama.sh TAG ARGS` | `perf record` of llama-server (CPU samples), via `sonic-f44`; see trap 14 |
| `vramgrow.sh TAG UB CACHE [args]` | VRAM after load / cold prefill / decode |
| `crash.sh`, `turns.sh`, `regroup.sh` | borrow-8 fault repro; multi-turn run; edited-request correctness |
| `prof-strata.sh TAG CFG` | rocprofv3 over Strata; sets `STRATA_PROF_OUT`; the engine process is `strata-host` |

`decode_window.py` prints a `MOE` line with the request's cache stats.

TEMP env-gated diagnostics in the `gsched` worktree: `LLAMA_GRAPH_STRUCT` (+`FUSE` records),
`LLAMA_UNFUSED_LOG`, `LLAMA_SPEC_TRACE`, `LLAMA_SPEC_PHASES`, `LLAMA_TPROBE`.

## 8. Doc index, with status

| doc | status |
|---|---|
| [01 MoE cache host round trips](01-moe-cache-host-roundtrips.md) | **LANDED** — the big win, ~9 ms/token |
| [02 Kernel count and op fusion](02-kernel-count-fusion.md) | **AUTHORITATIVE** for the cost model; cross-model counts |
| [03 BF16 matvec](03-bf16-matvec.md) | open, never investigated. Its "concatenate weights at load" fix is **refuted** by 11 |
| [04 Spec verify breaks HIP graphs](04-spec-verify-breaks-graphs.md) | **RESOLVED** — `hipGraphInstantiate` is 0/round now (10) |
| [05 Expert uploads and prefill](05-expert-uploads-and-prefill.md) | decode part landed with 01; **prefill still open, never profiled** |
| [06 Split-window pipelining](06-split-window.md) | design only, not built |
| [07 Spec round structure](07-spec-round-structure.md) | **premise refuted by 11** — the MTP gap is dispatch, not host handoffs. Scheduler findings still valid |
| [08 tandem.cpp comparison](08-tandem-comparison.md) | done; ports 1–4 no gain, GDN_REPLAY landed |
| [09 gsched / host prologue](09-gsched.md) | **premise superseded**; async inputs + PLE landed |
| [10 Device-resident MTP round](10-device-resident-round.md) | **shelved** — phase A null twice (2026-12-02 and 12-06); premise refuted by 11 and 12 |
| [11 Kernel dispatch](11-kernel-dispatch.md) | the dispatch investigation. Long and contains superseded passes; **this file supersedes its conclusions** |
| [12 MoE cache misses and VRAM](12-moe-cache-misses-and-vram.md) | **CURRENT** for the MTP gap. CPU-miss doorbells are the stalls; hit rate and slot-0 VRAM are the levers |
| [13 Miss path cost and overlap](13-miss-path-cost-and-overlap.md) | **IN PROGRESS** — hit rates agree on one basis (rows: MTP 88.4 vs 88.6%); the MTP gap to Strata (80 vs ~109 t/s) is per-kernel tuning, not the cache: Strata with its 24+11 gfx11 switches off falls to 82 t/s, each switch is worth 2-10%; four llama kernel experiments (q8 HC, dedupe, LDS grids) were neutral or negative and are calibrated against those per-switch numbers |

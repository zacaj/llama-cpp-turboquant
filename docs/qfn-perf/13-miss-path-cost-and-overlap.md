# 13 — The cost of a cache miss: CPU doorbell vs PCIe upload, and whether to overlap them

Status: **in progress** (started 2026-12-11). Keep this file current: add a dated line under "Log" for every result, and move
settled items out of "Open".

Scope: what one MoE cache miss costs on the critical path of a decode token, on the CPU path (doorbell) and the PCIe path
(in-graph upload), and what bounds both. Not in scope: the hit rate and VRAM (see 12), kernel dispatch count (see 11).

## Question

Strata decodes about 28% faster than the fork with no speculation (54.4 vs 42-47 t/s on the `code` prompt) at a higher hit
rate (91 vs 85%). Cache size explains little of it (12; sweeps 10-11: +1.6 GiB cache, hit rate +4.5 points, decode within
noise). Two ideas about the miss path:

1. **Make the CPU miss path cheaper** (a doorbell costs ~229 us, ~1.2 ms per token of GPU stalls in the no-spec gap table, 00 section 2).
2. **Overlap the miss uploads with the CPU doorbell work** (an in-graph upload stalls its layer; Strata's PCIe-read experts
   run beside the CPU work).

## What is known

**One doorbell** (12; window with cache 10,340, borrow 2048): 4,678 doorbells with misses computed 21,031 expert rows, about
4.5 experts each. CPU time per doorbell: quantize 8.7 us, gate/up **143.6**, activation 3.3, down **73.6**, total **~229 us**.
The steady-state GPU gaps of 200 us and more (4-5 per round, 230-310 us each) match that cost.

**Bytes per miss.** An expert is about 1.65 MiB (sweep 5: 63,490 MiB over 38,374 swaps), so a doorbell reads about
4.5 x 1.65 = **7.4 MiB** of host RAM, about 4.9 MiB in gate/up and 2.5 MiB in down (a 2:1 split assumed, not measured).

**Memory bandwidth** (`tools/dram-vs-pcie-bw.cpp`, built with `hipcc -O2 -mavx2`; 265K, DDR5, threads pinned to CPUs 1-7,
uploads from a pinned buffer on CPU 0; 2 s per row, unloaded machine):

| | CPU read (GB/s) | PCIe H2D (GB/s) | total (GB/s) |
|---|---|---|---|
| PCIe alone | - | 25.5 | 25.5 |
| 1 reader | 26.7 | - | 26.7 |
| 3 readers | 56.4 | - | 56.4 |
| 5 readers | 69.0 | - | 69.0 |
| 7 readers | **72.4** | - | **72.4** |
| 1 reader + upload | 21.3 | 25.3 | 46.7 |
| 3 readers + upload | 42.9 | 25.4 | 68.3 |
| 5 readers + upload | 47.5 | 23.9 | 71.4 |
| 7 readers + upload | 49.5 | 22.6 | **72.1** |

Reading it:

- The ceiling is **~72 GB/s** of host DRAM reads, reached by 5-7 plain readers. A single reader gets 27 GB/s.
- CPU reads and PCIe uploads **share that ceiling**: with 7 readers the upload costs the readers 32% (72 -> 49.5) and takes
  only 11% off its own rate, and the total stays at 72. Both paths read the same expert bytes from host RAM, so a miss costs
  the same DRAM traffic either way.
- **The doorbell kernels run at ~34 GB/s** (gate/up 4.9 MiB in 143.6 us, down 2.5 MiB in 73.6 us), **47% of the 72 GB/s** that
  7 plain readers reach. The byte counts are approximate (average expert size, assumed split).
- An upload of one doorbell's bytes (7.4 MiB) takes about 290 us at 25.5 GB/s, a little more than the CPU path's 229 us. (The
  old tuning script measured 28.6 GiB/s, about 30.7 GB/s; this test got 25.5 with a single stream and no tuning.)

## What follows

- **Overlap cannot raise total throughput once the CPU path is saturated.** It is not saturated (47% of the ceiling), so there
  is some room, but running uploads beside the doorbell costs the doorbell up to a third of its bandwidth. This agrees with
  the flat PCIe-share sweeps (Strata 0-0.55, ours ADMIT 0-64) and with the 29% slower doorbell seen at ADMIT=2 (12, sweep 5).
  Expectation: a few percent at most. Not built.
- **The miss path cost is the lever, not the overlap.** If the doorbell kernels reached the plain-read ceiling, gate/up and
  down would take about 100 us instead of 217 us, saving about 0.5 ms per round at ~4.5 doorbells per round.
  - Why they fall short is **not known**. Candidates: the IQ3_XXS / IQ4_NL dequant-and-dot is compute-bound at 34 GB/s with 7
    threads; the split of rows over threads is uneven (4.5 experts do not divide over 7 threads); wake-up and sync costs
    inside the 229 us are counted as bandwidth.
  - The measured 229 us also hides latency: thread-pool wake-up, quantize and the final sync are not bandwidth.

## The CPU path, as read (2026-12-11; `cpu_compute` and `cpu_task_*` in `src/llama-moe-cache-fork.cpp`)

- **Shapes** (Swift-Qwen3.8-Flash): `n_embd` 2560, expert FFN width `n_ff` 640. Gate and up rows are 2560 elements, **down rows only 640**.
- **Types of the cached experts** (cache init log): `q2_0` in 30 layers, `iq4_nl` in 18. Q2_0 is the fork's own type; its x86 dot is an
  AVX2 loop over two 64-weight blocks per step, with one float horizontal sum per row.
- **Per doorbell**: quantize the input row(s), then three pooled phases, each ending in a barrier: gate+up (`n_cpu * 20` tasks of
  32 rows, gate and up rows dotted in turn), activation (`n_cpu` tasks, scalar `expf` over 640 values and a requantize), down
  (`n_cpu * 20` tasks of 128 rows). With ~4.5 experts that is ~90 tasks per phase for 7 threads (~13 each).
- **One `vec_dot` call per weight row** (`nrc = 1`, through a function pointer), reading short rows (180-1440 B).
  *First hypothesis: the per-call overhead dominates, so the kernel runs far below the DRAM ceiling. **Refuted by the
  microbenchmark below**: the dot calls alone reach 48-56 GB/s on 7 threads.*
- The barriers (CAS epoch publish, spinning helpers, 2 ms spin after a run) are cheap in themselves, but each phase waits for its
  slowest task; with 13 tasks per thread and a 90-task phase one extra task is ~8%.

## The dot kernels alone (2026-12-11, `tools/vecdot-bench.cpp`)

The same `vec_dot` function pointers the doorbell calls, on random-quantized rows of the real shapes, 512 MiB per thread so every
call reads DRAM, threads pinned to CPUs 1-7, 1.5 s per row, `-O2 -mavx2` against `build-rocm` ggml-cpu:

| type, row | row bytes | 1 thread | 7 threads (per thread) | 7 threads total |
|---|---|---|---|---|
| Q2_0 gate/up, n=2560 | 720 | 104.7 ns/row, 6.9 GB/s | 100.6 ns | **50.1 GB/s** |
| IQ4_NL gate/up, n=2560 | 1440 | 136.4 ns, 10.6 GB/s | 180.1 ns | **56.0 GB/s** |
| Q2_0 down, n=640 | 180 | 28.0 ns, 6.4 GB/s | 26.0 ns | **48.4 GB/s** |
| IQ4_NL down, n=640 | 360 | 34.5 ns, 10.4 GB/s | 45.5 ns | **55.3 GB/s** |

- **IQ4_NL is nearly bandwidth bound** at 7 threads (56 of 72 GB/s; per thread it slows from 136 to 180 ns as the threads
  contend). **Q2_0 is compute bound**: 100 ns per row at 7 threads is the same as at one thread, 50 GB/s with room to the
  ceiling. At 5.5 GHz, 105 ns is ~575 cycles for 40 blocks, ~14 cycles per 64-weight block.
- Predicted doorbell time from these rates for 4.5 experts and 7 threads (5,760 gate/up rows, 11,520 down rows):
  gate/up 82 us (all Q2_0) to 148 us (all IQ4_NL), down 43-74 us. The measured 143.6 and 73.6 us are therefore **not far from
  the IQ4_NL layers' kernel time**; for the Q2_0 layers the measured time is ~30-35% above the kernel time. (Which layers
  ring most is not known: a layer-weighted figure needs the per-type doorbell counts, open item 4.)
- So, corrected: the kernels run at **70-78% of the DRAM ceiling**, and the 34 GB/s I derived for the whole doorbell mixes
  both types and the per-phase overhead. The remaining levers are (a) the Q2_0 dot (compute bound, up to ~+40% before it hits
  the ceiling) and (b) the overhead around the dots, roughly 30% of a Q2_0 doorbell (barriers, imbalance, wake-up, quantize).

## Q2_0 dot: a 4-row variant (2026-12-11, `tools/q2_0-dot4-bench.cpp`) — no gain

Tried first: 4 weight rows per call sharing the `y` loads and `sum(y)` (the `-1` offset term, one dpbusd per 32 weights saved), the
same unpack as ggml's kernel, `-march=native` (AVX-VNNI). Exact to 2.3e-5 relative vs ggml's `vec_dot` over 64 rows.

| | 1 thread | 7 threads (per thread) | 7 threads total |
|---|---|---|---|
| ggml `vec_dot` | 109.8 ns/row | 105.7 ns | 47.7 GB/s |
| 4-row, shared `sum(y)` | 103.0 ns/row | **179.0 ns** | 28.2 GB/s |

6% faster on one thread, **much slower on 7** (four interleaved row streams, probably prefetcher or register pressure). The unpack
(6 vector ops per 32 weights: zero-extend, two shift+or, and) is what costs, and both versions share it. A real gain needs a
cheaper unpack (a pshufb layout, or a repacked on-host layout the doorbell reads), which is a bigger job with a bounded payoff:
even reaching the DRAM ceiling takes a Q2_0 row from ~105 to ~70 ns, about 10% of a doorbell's gate/up time.

## Strata check (2026-12-11): the "doorbell stalls" are not doorbells

Read the saved no-spec traces (`~/tmp/llama-ab/prof-{llama,strata}-nospec-1209`, 150-token window) to see how Strata hides the CPU
work, and found the premise needs correcting.

**Strata** uses the same design: all experts pinned in RAM, the CPU computes the misses in place at the same time as the GPU
works on the cached ones (own AVX kernels, ggml's for i-quants; `HOW_IT_WORKS.md`). One MoE layer in the trace: `doorbell_publish`
-> shared expert and routed work -> `native_gu_fused` / `native_down` on the resident experts -> `wait_flag_ge` (1.4-1.7 us when
the CPU is done) -> `add_hits`; about 160 us from publish to the end of the layer. Over the window `wait_flag_ge` totals 66 ms
(0.44 ms per token, 3 us average) and `doorbell_publish` 28 ms (0.19 ms per token).

**llama**: the same layer shape (`moe_cache_resolve` -> shared expert -> cached experts -> `moe_weighted_reduction_merge`, which
spins for the doorbell: 90 us in the sample layer, 0.53 ms per token over the window).

**The big gaps are somewhere else.** `gapwhere.py` on the llama trace (GPU idle >= 200 us, between which pair of events):

| gap, llama no-spec | count (150 tokens) | total | per token |
|---|---|---|---|
| device-to-host copy -> host-to-device copy | 150 (one per token) | 124.7 ms | **0.83 ms** |
| device-to-host copy -> device-to-host copy | 109 | 66.1 ms | 0.44 ms |
| all others | 5 | 1.8 ms | - |

Strata has no gap of 200 us or more except three one-offs (1.1 ms in total). So the **1.2-1.3 ms per token that 00-STATE and 12
call "doorbell stalls" is a per-token host round trip**: the logits come back (D2H), the host does something, and the next input
goes up (H2D). One sampled gap (1.8 ms) has no HIP call for ~1.2 ms in the middle: that is pure host work between two stream
syncs (sampling, the server's slot and response handling), not a doorbell. Doorbells happen ~35 times per token; there are only
~1.7 such gaps per token. The old reading ("4-5 gaps per round, each matching the 229 us doorbell cost") matched in magnitude only.
Not yet checked: that the MTP round's 4-5 gaps are the same thing (they are likely the D2H->H2D of each round's verify).

Per token the llama-Strata wall gap is 2.5 ms (24.8 vs 22.3); this host gap is about half of it.

## Host gap A/B: backend sampling and the reasoning budget (2026-12-12)

No-spec `code` prompt (600 tokens, 16K ctx, `-ub 4096 --moe-borrow-ub 31`, cache 14,371 MiB, `LLAMA_QWEN4EXP_NO_PLE=1`, 512 MiB
internal reserve), 6 samples per server, 3 servers per arm, interleaved. Hit rate 91.4-91.9% in every run (Strata: 91.2%).

| arm | decode median per server (t/s) | mean |
|---|---|---|
| `--reasoning-budget 6000`, CPU sampling (sweep 12) | 46.2, 47.8, 48.1 | 47.4 |
| `--reasoning-budget 6000` + `--backend-sampling` (sweep 12) | 47.1, 47.1, 47.9 | 47.4 (ignored: the server logs `backend sampling is not compatible with reasoning budget, disabling`) |
| no reasoning budget, CPU sampling (sweep 13) | 48.5, 48.3, 48.3 | **48.4** |
| no reasoning budget + `--backend-sampling` (sweep 13) | 49.6, 49.4, 49.4 | **49.4** |

- `--backend-sampling` is **+1.1 t/s (+2.2%)**, every server of that arm faster than every server of the other: about **0.45 ms per
  token**, roughly half of the 0.83 ms D2H->H2D gap. The sampler chain (top-k 20, top-p, min-p over the ~248K vocab) was the
  CPU part of it. The rest, ~0.4 ms per token, is still host work.
- The reasoning budget costs about the same (+1.0 t/s from dropping it, different sweeps, so only suggestive).
- Backend sampling is **silently disabled** by a reasoning budget (a warning per request, no failure). A config that sets both gets
  neither's benefit nor an error. (Strata's decode is 54.4 t/s at the same hit rate, so ~5 t/s, 10%, remains.)
- `NO_PLE=1` and the 14.4 GiB cache (hit rate 91.7%) were in these runs and not in the 42.5 t/s baseline, so 42.5 -> 48.4 mixes
  those two with the sampling and budget changes; they were not isolated.

## perf of the main thread (2026-12-12)

`perf record -e cpu-clock:u -F 2999 --call-graph dwarf` of the server over ~2.5 s of a 150-token decode (the config of sweep 13,
`--backend-sampling`; `decode_window.py`'s temperature-0 story prompt: 52.8 t/s, hit rate 97.8%, so an easy prompt for the cache),
43,019 samples. Method: perf in the Fedora distrobox (`dnf install perf` there), the server started by perf with the **host's**
loader and libs (`/run/host/usr/lib64/ld-linux-x86-64.so.2 --library-path ...`, the toolbox glibc is too old) and the model
by its resolved `/var/mnt/...` path (`/mnt` differs in the toolbox). Attaching to a running server fails (`dummy:u` EACCES);
script: `~/tmp/llama-ab/perf-llama4.sh`.

| thread | share of samples | what it does |
|---|---|---|
| main (the server loop and the decode) | 16.0% (~2.3 s of the 2.5 s: always running) | **15.4% in `rocr::core::BusyWaitSignal::WaitRelaxed`** (spinning for the GPU); everything in llama, ggml and the sampler together is under 0.7% |
| doorbell leader | 17.3% | 12.7% in its spin loop (`init_cpu_misses` lambda), ~1.5% in `vec_dot` |
| 6 pool helpers | 10.6% each | ~4.9% in the helper spin loop, ~2.8% unresolved (the `pause` loop), ~1.4% in `vec_dot` |
| HSA async-events thread | 3.1% | |

- **The main thread has no host work to speak of**: it is 96% in the GPU wait. So the gap between the logits readback and the
  next input upload is not CPU work on the main thread (the sampler included, now on the GPU). It is wait: latency of the
  synchronize / signal round trips and anything the GPU does or does not have queued.
- The doorbell workers mostly spin: `vec_dot` and quantize are 8.6% of all samples, ~1.2 s of CPU in 14.3 CPU-s. Server log
  (whole run, warm-up and two requests): 4,326 doorbells, 9,446 rows (2.2 per doorbell), **126 us per doorbell** (quantize 3.7,
  gate/up 84.7, act 1.8, down 36.2).
- **Correction: the 13 syncs per token are not the cause.** From the rocprof API traces of 2026-12-09 (150 tokens), the
  `hipStreamSynchronize` calls by duration:

  | duration | llama per token (time) | Strata per token (time) |
  |---|---|---|
  | under 2 us (already done) | 9.0 (0.00 ms) | 0.3 (0.00 ms) |
  | 2-20 us | 0.2 (0.00 ms) | 0.7 (0.00 ms) |
  | 20-200 us | 2.7 (0.27 ms) | 0.3 (0.01 ms) |
  | 0.2-2 ms | 0.1 (0.03 ms) | 1.0 (1.02 ms) |
  | over 2 ms (the token's compute) | 1.0 (22.06 ms) | 0 |

  Nine of llama's 13 are no-ops. The token loop in llama is: 14 `hipGraphLaunch` queued in ~0.9 ms of host time, 2 small
  copies, then one long synchronize for the whole token. Strata never blocks the host for a token's compute (its longest sync
  is 0.2-2 ms, once per token): it samples on the GPU (`sampler_greedy_kernel`) and streams the token out, so there is no
  per-token host round trip to wait for. llama has one: readback, host, next input upload, relaunch. The ~0.4 ms per token
  still left after `--backend-sampling` is probably that round trip's latency (wake-up from the busy-wait, a small D2H and H2D
  copy each, the first graph launch), not CPU work: perf shows <0.7% of the main thread's samples outside the HSA wait, ~0.1 ms
  per token. Not measured directly; a rocprof of the current config would show the D2H->H2D gap that is left.

## The token-boundary gaps with `--backend-sampling` (rocprof, 2026-12-12)

Same 150-token window and `gapwhere.py` (GPU idle >= 200 us, by the pair of events around it), current config (`--backend-sampling`,
`NO_PLE`, cache 14.4 GiB; 43.5 t/s under the profiler, which slows copies and API calls, so only the comparison with the
CPU-sampling trace of 12-09 is meaningful):

| gap | 12-09, CPU sampling | now |
|---|---|---|
| token's compute -> H2D of the next input | 150, 124.7 ms (0.83 ms/token), after a D2H | 149, 72.8 ms (0.49 ms/token), after `__amd_rocclr_copyBuffer` (a device copy) |
| D2H -> D2H | 109, 66.1 ms (0.44 ms/token) | 72, 50.3 ms (0.34 ms/token) |
| other | 1.2 ms | 18 ms (0.12 ms/token): two long ones, 12.4 ms in 2 |
| **total** | **192 ms, 1.27 ms/token** | **141 ms, 0.94 ms/token** |

Backend sampling took 0.33 ms/token off the profiled gaps (the unprofiled A/B measured 0.45). What is left is ~0.9 ms/token of GPU
idle at the token boundary that is not CPU work on the main thread (perf: it waits). Strata has none (no gap >= 200 us). The
sampled token still goes back to the host, which uploads the next input (the H2D after the device copy) before the next graph can
start. The lever is **feeding the sampled token back to the next graph on the device**, so there is no per-token readback and
upload; the profiler's inflation means the true unprofiled cost is smaller (~0.4 ms/token estimated above).

## What fills the token-boundary gaps: the swap uploads (2026-12-12, same `gap-bs` trace)

`run_memory_copy_trace.csv` against the kernel timeline (150 tokens, profiled, so absolute times are inflated):

| | per token | copy time | kernels running meanwhile |
|---|---|---|---|
| H2D copies | **24.9** | 0.67 ms | 47.5% (the rest, ~0.35 ms/token, with the GPU idle) |
| D2H copies | 2.2 | 0.07 ms | 0% |

- The 180 kernel-idle gaps of 200 us or more (0.73 ms/token) contain 679 H2D copy starts, 3.8 per gap.
- 24.9 H2D per token matches the swaps: the same run reported ~5,900 swaps per 600 tokens, ~10 per token, three tensors each (~0.55 MiB,
  22-39 us at ~25 GB/s), 16.5 MiB per token, 0.67 ms/token of copy engine time.
- **Correction after reading the code** (`before_compute`, `upload_swaps` in `src/llama-moe-cache-fork.cpp`): the swap uploads are
  *already* on their own stream (`d.upload`, a second backend of the device), issued at the start of a call so that they run
  beside the graph that follows, and their completion is only waited for at the next call. What `before_compute` does on the
  host before each graph: sync the compute stream, read the lookup logs (D2H), sync, replay them into the CRF (`replay_logs`),
  sync the upload stream and complete the last swaps, pick new swaps, publish the state (H2D), queue the ~25 swap copies. The
  graph launches after that. So the copies are not on the graph's stream; what is on the critical path is the host's work and
  the ~30 API calls before the launch.
- **perf says that host work is small**: under 0.2% of the main thread's samples in `before_compute`, `replay_logs` and the HIP
  copy calls together. Under rocprof every API call is several times slower, which is what stretches the gap: the profiled
  0.9 ms/token is an upper bound, the unprofiled cost is probably 0.1-0.3 ms/token (the wake-up from the busy-wait plus those
  calls). There is no unprofiled measure of the GPU idle time at the token boundary yet; the GPU-wait counter does not cover it.

**Where that leaves the ~5 t/s (10%) to Strata** (49.4 vs 54.4 t/s at the same hit rate): the 12-09 no-spec table gives ~1.0 ms/token
of kernel efficiency (llama's `mul_mat_vec_q_moe` against Strata's fused `native_gu_fused`; bf16 matvecs), ~0.3-0.8 ms of cache
machinery kernels (`moe_cache_resolve` 6.5 us x 48, the merge, the copy), ~0.1-0.4 ms at the token boundary, and the exposed
doorbell wait (0.7 vs ~0.4). None is large alone; the cheap items are used up.

## The live wait counter with MTP (2026-12-12, sweep 15)

`code` prompt, 4 servers x 4 samples of 600 tokens, the `draft-mtp` sidecar (`--spec-draft-n-max 4`, Q2_0-expert draft, 
`--spec-draft-n-ubatch 256`), borrow 31, cache 13,375 MiB, `NO_PLE`; two arms with `--backend-sampling`, two with host sampling:

| arm | decode t/s per sample | hit rate | GPU waiting for CPU (ms/token) | draft accept / depth |
|---|---|---|---|---|
| `--backend-sampling` a | 78.6, 87.4, 79.9, 83.5 | 82.7-86.9% | 2.13, 1.22, 1.51, 1.23 | 0.65-0.70, depth ~3.45 |
| host sampling a | 84.5, 84.9, 80.4, 85.8 | 83.4-86.7% | 1.84, 1.31, 1.50, 1.21 | 0.67-0.75, ~3.5 |
| host sampling b | 79.3, 89.6, 75.5, 79.2 | 83.5-86.9% | 1.90, 1.20, 1.35, 1.26 | 0.62-0.75, ~3.4 |
| `--backend-sampling` b | 79.3, 87.4, 81.0, 86.0 | 83.8-86.5% | 1.84, 1.42, 1.25, 1.38 | 0.65-0.72, ~3.4 |

- **Sampling mode makes no difference with MTP** (means 82.9 vs 82.4 t/s, sample spread +-6): the verify window already reads the
  tokens on the host.
- **The exposed doorbell wait is large with MTP: 1.2-1.5 ms/token once warm (about 1.33), ~11% of a 12 ms token** (no-spec: 0.7 ms,
  3.5%). A round is ~3.45 tokens, so **~4.6 ms of the ~41.6 ms round is the GPU waiting for the CPU's miss rows** (1.8-2.1 ms/token
  in the first sample, which includes the warm-up swaps). The 12-06 trace had 3.6 ms/round of stalls for llama and 0.6 for Strata;
  with Strata's `wait_flag_ge` spin (1.1 ms/round) that is ~1.7 ms/round for Strata, so **~2.9 ms of the 9.7 ms/round gap** is this.
- The hit rate here is 82.7-86.9% against Strata's 94.5% in the old table (12.15 GiB cache, `code`-class prompt), with a cache that
  is now bigger than Strata's. So the lever is the hit rate / what is cached, and the CPU path cost per miss, more than capacity.

## MTP: expert overlap by draft depth, and the swap rule vs Strata's (2026-12-12, sweeps 16-18)

**Overlap** (`tools/mct_depth.py` on a `LLAMA_MOE_CACHE_TRACE` of one MTP run, `code` prompt, target model only; 256 verify windows of k=5,
48 layers). A record holds `k*8` ids, so the token index in the ubatch is the depth.

| depth | experts shared with token 0 | with the previous token |
|---|---|---|
| 1 | 0.39 | 0.39 |
| 2 | 0.31 | 0.37 |
| 3 | 0.27 | 0.38 |
| 4 | 0.24 | 0.38 |
| plain decode, consecutive (k=1) | | 0.32 |

Adjacent tokens share ~38% of their 8 experts at every depth (a bit more than plain decode's 32%); overlap with the window's first token
decays to 0.24. A 5-token window touches ~25-30 distinct experts per layer, which fits MTP's lower hit rate (83-87% vs 91% no-spec) and its
larger exposed wait. The MTP head's own experts are not in the trace.

**Half-life** (sweep 17, MTP, `LLAMA_MOE_CACHE_HALF_LIFE`, 2 runs each): no effect. Hit 85-86% at 128/64/32/16; decode 79/79/77/76 t/s (noise
is as large). Swaps per graph 51/95/154/154 (uploads 63 -> 202 GB), so shorter only costs bandwidth.

**Strata's rule** (`peer_experts.cpp` `adapt`, `generate.cpp`): the same 1.5 gain, plus a candidate floor of a decayed count >= 2.0, up to 160
swaps per round, one round per verify window (`--adapt-every 1`), decay 0.97 *per round* (half-life ~23 rounds = ~23 tokens no-spec, ~80 with MTP),
every window row counted incl. rejected drafts. Its logs show ~40 swaps/window with MTP (~10 no-spec). Ours: ~51 per graph, ~2 graphs per round
(estimate), so ~2.5x more.

**Candidate floor** (sweep 18, a temporary `LLAMA_MOE_CACHE_SWAP_MIN`, reverted): 0/1/2/3 -> swaps per graph 51/47/45/30, hit 85.5/84.7/84.1/83.0%,
decode within noise. A floor does not help; at 3 it hurts. The churn from low-history candidates is not the gap to Strata.
**Hit-rate accounting differs (checked in `expert_source.cpp`):** ours counts *unique* experts per layer lookup (`replay`: `uniq`, hits/(hits+misses)).
Strata counts hits per *row* (`++d.cache_hits` per token-expert slot, 5443/5917/6153) but misses per unique job (`multi_misses += njobs`; "entries"
= rows of those jobs, 4.24 vs 3.72 jobs). Its 31.7 hits / 3.7 CPU = 89.5% therefore mixes the two and overstates the unique-expert rate;
per row it is 31.7/(31.7+4.2) = 88.2%. A window with repeated experts counts them several times as hits. So the 85.8% vs ~89% gap is partly an
accounting artifact; the real gap is smaller by an unknown amount (needs Strata to report unique hits, or us to report per-row).

**Hit rate on one basis (2026-12-13, rows = token-expert pairs, `hit_rate_rows`; `code` prompt, `bench.py`):**

| | rows hit | decode t/s |
|---|---|---|
| llama no-spec (2 servers x 3 requests) | 91.3, 92.0 | 50-51 |
| Strata no-spec (earlier notes) | 91.2 | ~54 |
| llama MTP (1 server x 2 requests) | 88.4 (distinct experts: 84.6-86.3) | ~76-83 |
| Strata MTP (re-run today, 3 requests) | **88.6** (87.0, 88.6) | **104.4** (97-108) |

The 94.5% quoted for Strata's MTP was from an older run; today both engines fall by ~3 points from no-spec to MTP and agree within noise, so
**the hit rate is not the MTP gap**. Strata's earlier timing line (2.96 tokens in 28.95 ms/window = 9.8 ms/token) against ours (3.45 tokens in
~43 ms = 12.5 ms/token) is a 2.7 ms/token (~22%) gap with equal hit rates and a larger cache for us. The last per-phase profile is the 2026-12-06
table in doc 12 (kernels +3.8 ms, small gaps +2.7, stalls +3.0 per round for llama); it predates the current builds, so a fresh rocprof of
both on the same prompt is the next step.
Counting: Strata counts hits per row (`++d.cache_hits` per token-expert pair) and misses per unique job in its timing line only; its DONE-line
`hit_rate` is per row for both (hit and miss rows).

## MTP head-to-head on current builds (2026-12-13, rocprofv3, the 150-token `decode_window.py` window, 3 requests' worth of warm-up first)

Same window and prompt for both (`prof-llama2.sh mtp-now`, `prof-strata.sh smtp-now` with the profiler wrapper config). Profiled speeds: llama 44.1 t/s,
Strata 69.1 t/s (unprofiled ~85). Drafts accepted this window: llama 58/159, Strata 72/130 (so llama ran ~92 rounds for 150 tokens, Strata ~78:
**per-token, not per-round, is the comparison**). Hit rate on this window: llama 96.3% by rows (distinct 95.6%), Strata 94.5%.

| per generated token | llama | Strata |
|---|---|---|
| kernels launched | 1,580 | 1,115 |
| GPU busy (sum of kernel durations) | 13.3 ms | 10.0 ms |
| gaps < 10 us | 5.6 ms (227k gaps) | 4.0 ms (158k) |
| gaps 50-1000 us | 2.2 ms (2,398 gaps) | 0.27 ms (405) |
| gaps 1-5 ms | 1.5 ms (85) | 0.03 ms (1) |
| API calls | 460 | 124 |

(the llama window also has one 2.06 s idle gap, before the first token, excluded above.) Profiling inflates the llama gaps (69k HIP calls
vs Strata's 18.6k; its 44 vs ~80 t/s), so the gap columns overstate the unprofiled gap, but the kernel row does not: **llama does ~33% more GPU
kernel work per token (13.3 vs 10.0 ms) with ~42% more launches**, and has far more medium/large gaps (host round trips and doorbell waits).
Top llama kernels: `mul_mat_vec_q` 501 ms (31k launches), `mul_mat_vec_q_moe` 401, `mul_mat_q_few_wmma` 162, `moe_weighted_reduction_merge` 98,
`topk_moe` 49, `moe_cache_resolve` 36, `quantize_q8_1` 34 (25k launches). Strata's kernel names are truncated in the CSV.

**Kernel time by family, ms per generated token** (same profile pair; Strata's families read from its kernel names and sources, so approximate):

| family | llama | Strata |
|---|---|---|
| hyper-connection (HC) projections: llama bf16 `mul_mat_vec_f` HC matvecs 2.5 + `dsv4_hc_pre/post` 0.3; Strata `gr_up_q8_q32` + `gr_down_q8_fast` (`gr.cu`/`fused_gr.cu`, "gated residual / hyper-connection") + `rdna_gr_*` | ~2.8 | ~1.5 |
| routed experts + routing (llama `mmvq_moe`, `wmma`, `merge`, `topk_moe`, `resolve`; Strata `native_gu_fused`, `native_down_*`, `s26_*`, `route*`) | 5.0 | 2.2 |
| other dense matvecs (llama `mul_mat_vec_q` 3.3; Strata `rdna_kq`, `q6k`, `q5_k`, `small_mmvq`, `mmvq_multi`: which are dense and which expert is a guess) | 3.3 | 3.0-3.5 |
| doorbell / wait plumbing (Strata `wait_flag_ge`, `copy_rows_from_mapped`, `publish`, `fetch_blobs`) | in `merge`/`resolve` above | 0.8 |
| everything else (GDN, norms, elementwise, quantize, attention, sampling) | ~2.2 | ~1.9 |
| total | 13.3 | 10.4 |

**What llama's `mul_mat_vec_f` launches are** (GGUF tensor types plus the kernels' grid sizes): the bf16 ones are the hyper-connection projections,
`blk.N.hc_{attn,ffn}_{up,down}.weight` (bf16, 10240 <-> 320, four per layer: grid 81920 = the 320-row side, 327680 = the 10240-row side, in
ncols variants 1-5 for the verify width), plus `ssm_alpha/beta` (bf16, 2560 x 48) and the f32 `ffn_gate_inp` router (512 rows, `float, float` variants).
So ~190+ launches per forward pass (4 x 48 layers), ~2.5 ms/token of kernel time at 12-15 us each, whatever the width.
**Correction to the table's reading:** Strata's HC work probably lives in other kernels (it has `STRATA_HC_Q8_TC` / `HC_Q8_BF16TC` paths, and the
`rdna_kq_kernel` 11k launches may be them), so a bf16-only comparison is not like-for-like. Confirmed afterwards: Strata's `gr_*` kernels ARE its HC (`gr.cu`: "the gated residual / hyper-connection"), run as q8 kernels, ~1.5 ms/token against our ~2.8 (-1.3).
The two biggest differences are therefore the routed-expert path (~+2.8) and HC (~+1.3); a Strata-style q8 HC kernel is the first concrete item.

**Experiment: the HC projections as q8_0 (2026-12-13, `LLAMA_HC_Q8=1`, a temporary load-time bf16 -> q8_0 conversion in the loader, reverted):**
MTP `code` prompt, 3 servers each, interleaved. Baseline 79.5 / 82.7 / 82.3 t/s (88.6-88.9% rows hit), q8 78.5 / 70.8 / 76.4 (88.0-88.4%): **~6% slower**,
no gain. The microbenchmark (`test-backend-ops`) had shown the bf16 10240x320 matvec at 7.8 us = ~840 GB/s, i.e. already bandwidth-bound, so q8
halves the bytes but each `mul_mat_vec_q` also needs a `quantize_q8_1` launch for the activation (one more small kernel per matvec), and the matvecs
are launch-latency-bound at this size. The q8 build also allocated ~637 MiB more on the device (4,360 vs 3,722 MiB model buffer; cause not found,
likely both copies were created), which cost ~1.5 points of cache residency (32.6 -> 31.1%), so the A/B is slightly unfair to q8, but the hit
rate moved only ~0.5 point. Conclusion: **weight precision is not the HC lever; launch count is**. Strata's win is fusing (its `gr_*` kernels
quantize the activation and run up/down in one kernel each), so the item is a fused HC down+up kernel, not a q8 weight copy.

## Scope: a fused HC mix op (2026-12-13, read only)

Today (`build_hc_mix` / `build_hc_combine`, `src/models/qwen4exp.cpp`), per HC module (two per layer, so 96 per pass): `rms_norm`+`mul` (gamma), `mul_mat` on the
merged `hc_down|inject` weight (bf16, [10240 -> 320+4], already one matvec by `create_merged`), `scale`, `silu`, `mul_mat` on `hc_up` ([320 -> 10240]),
`dsv4_hc_pre_gated` (already fused: sigmoid*xn, mean over the 4 streams), then in `build_hc_combine` `sigmoid`, `scale`, `dsv4_hc_post`: about 9 graph
nodes, ~9 launches (some already fused by the backend), 2 of them the bf16 matvecs at 12-15 us each. Strata (`gr.cu`, `fused_gr.cu`: `gr_read`/`gr_write`) does a
module in two kernels (`gr_down_q8_fast`: norm + the down/inject GEMV with the K axis split in chunks; `gr_up_q8_q32`: finish the reduction, silu, the up
GEMV, sigmoid-gate, stream mean), and the write side in one.

**Proposal: `GGML_OP_DSV4_HC_MIX`** (inputs x [n_embd, hc, nt], gamma, `hc_down_inject`, `hc_up`; outputs mixed [n_embd, nt] and the inject weights
[hc, nt] with the `2*sigmoid` folded into the output so `build_hc_combine` only calls `dsv4_hc_post`), implemented as 2 kernels like Strata's
(the up GEMV needs the whole down reduction, so one launch cannot do both without a grid-wide barrier); bf16 weights stay as they are (no q8 copy; the
experiment above showed that is not the lever), fp32 activations and accumulation, so the numerics are the current ones, only reordered.
Gate it like the existing fused ops: `cparams.fused_dsv4_hc_mix` resolved in `resolve_fused_ops`, `supports_op` true only for the ROCm/CUDA backend and
nt <= 8 (decode and the draft; prompt batches keep the composite path), `res->add_fused_node`. The MTP head has its own HC (`nextn.hc_*`), same builder.

Touch list: `ggml.h`/`ggml.c` (op, name, shape rule), `ggml-cuda/dsv4-hc.cu(.cuh)` (two kernels, ~250-350 lines, template on nt 1..8) + dispatch in `ggml-cuda.cu`
(`supports_op`, `compute_forward`), a CPU reference in `ggml-cpu` (the existing HC ops have one, needed for `test-backend-ops` and for non-GPU splits),
`llama-context.cpp` (fused-op resolve) and `llama-cparams.h`, the two builders, and a `test-backend-ops` case compared against the composite graph.
Rough size 600-900 lines.

**Payoff, bounded:** HC is ~2.8 ms/token of kernel time against Strata's ~1.5, so at most ~1.3 ms/token (~10%, 80 -> ~88 t/s at 12.5 ms/token); a realistic 60-80%
of that is ~0.8-1.0 ms/token (~6-8%). **Risks:** the K-split reduction order changes the float rounding slightly (accept-rate drift, not a bug); the two-kernel
design still has one intermediate round trip (320 floats per token, tiny); `test-backend-ops` is the only verification before an end-to-end A/B.
**Checked afterwards: both cheaper steps are already in the build** (the kernel trace has no `unary` silu/sigmoid launches and only 9 `scale_f32`/token: the mmvf
epilogue already takes `post_op`/`post_scale`, and `dsv4_hc_post_rms_norm_mul` is fused). What is left per token is 300 bf16 matvecs (2.5 ms), ~65 `dsv4_hc_pre`, ~63 `dsv4_hc_post*`, norms.
Re-reading the numbers, those matvecs sit at the bandwidth floor (1.26 GB of bf16 HC weights per pass at ~800 GB/s = 1.6 ms/pass, 1.56 passes per token), so
Strata's advantage is probably *bytes* (its `gr_*_q8` kernels read q8 weights, ~0.63 GB/pass) delivered by its own kernel without a separate activation-quantize
launch. Revises the earlier 'fusion, not precision' reading: the q8_0 experiment lost because ggml's generic `mul_mat_vec_q` is a poor fit for 320-row matvecs, not because
fewer bytes do not help. A q8_0-weight matvec that reads f32 activations directly (a `mul_mat_vec_f` variant, ~150-250 lines in `mmvf.cu`) plus the load-time conversion
would be worth ~1.2 ms/token (~10%) by this arithmetic; untested.

Original list of partial steps (superseded): (1) fold `scale`+`silu` into the matvec's epilogue (the CUDA mmvf has a fusion hook for bias/activation; check it), saving 2 launches per module;
(2) move the `sigmoid`+`scale` of the inject into `dsv4_hc_post`, saving 2 more; these two need no new op and no new kernel.

**Experiment 2: a q8_0-weight matvec in `mmvf.cu` (2026-12-13, `LLAMA_HC_Q8=1`, patch saved at `~/tmp/llama-ab/hc-q8-experiment.patch`, reverted):** a q8_0 branch of
`mul_mat_vec_f` (f32 activations, no `quantize_q8_1` launch, keeps the epilogue fusions; pair-per-step loop, scale re-read per pair), routed to only for tensors named
`.hc_*`, with the loader converting the bf16 `hc_{attn,ffn}_{up,down}` weights at load. **The first experiment above was flawed**: the GGUF has *separate* `down` / `up` / `inject`
tensors (no merged `down_inject`), and my loader hack left the bf16 `ggml_dup_tensor` allocated beside the q8 one (+637 MiB), so that run also lost ~1.5 points of cache.
Fixed A/B (3 servers each, interleaved, MTP `code`): baseline 82.2 / 78.3 / 82.6 t/s (cache 13,375 MiB, hit 88.7-89.4%), q8 84.5 / 82.9 / 79.3 (cache 13,946 MiB,
model buffer -562 MiB, hit 89.6-90.0%): **+1.5% at best, inside the +-3 spread**. The hit rate gain (+0.6) is the larger cache. So the bandwidth arithmetic (~1.2 ms/token)
did not show up: the 12-15 us per launch in situ is latency, not bytes (the 7.8 us microbenchmark number is the best case, with the weights hot and nothing else running),
or my pair-per-step kernel is not at the floor. Not worth a harder kernel without first measuring the kernel in situ. Weight precision / fusion of the HC matvecs: both ruled out as
the 1.3 ms/token gap at this effort; what remains is Strata's HC *structure* (two kernels per module, `gr_*` splitting K across the whole GPU).

## Routed-expert path, first look (2026-12-13, the llama MTP profile, kernels grouped by type and grid)

**Correction to the family table:** `mul_mat_q_few_wmma` (1.08 ms/token) is not the expert path. By type and grid it is the dense few-row MMQ: the biggest launch is
Q5_K with grid 496640 = the 248K-vocab LM head (70 launches x 786 us = 55 ms), the others Q4_K/Q5_K projections. Strata's counterpart is `native_q5_k_mmvq_kernel` (0.55 ms/token,
which I had under routed experts' neighbours). Moving it: llama routed experts ~3.9 ms/token (not 5.0) against Strata ~2.2, so **+1.7**, and llama dense ~4.4 against ~3.0-3.5.

llama's expert kernels, per launch (Grid Y = token-expert pairs of the window: 20 / 40 / 50 for widths 2.5 / 5 / 6.25 rows of 8 experts):
- gate/up `mul_mat_vec_q_moe<Q2_0 (type 42), 2, false>` grid 40960: 22 us (Y 20), 46 us (Y 40), 54 us (Y 50).
- down `mul_mat_vec_q_moe<IQ3_S/IQ2_S/IQ2_XS/IQ4_NL, 2, true>` grid 10240: 56 us (Y 20), 100 us (Y 40), 125 us (Y 50).
- `moe_weighted_reduction_merge_f32` 35-44 us, `moe_cache_resolve` 8 us, `topk_moe` 10 us per layer.
Strata's: `native_gu_fused` 43 us, `native_down_lds` 22 us, `route_multi` 12.6 us per layer-window (all widths).
The down kernel is the outlier: 100-125 us at 5-6 rows against Strata's 22 us for the whole down. `mul_mat_vec_q_moe` scales roughly linearly with Y (one block per pair?), i.e. it does
not amortise the weight reads across the window's tokens that pick the same expert; Strata's `*_multi` kernels do (adjacent tokens share ~38% of their experts, see the overlap table).
**Confirmed in the source (`mul_mat_vec_q_moe`, `ggml/src/ggml-cuda/mmvq.cu:1081`):** grid = (rows / 2, experts used [+1 shared]), block = (warp, tokens): *each warp handles one
token's expert independently* ("No shared memory reduction needed since each warp works alone"; the launcher's own comment: "Expert rows are gathered per token, so a wider block adds
reduction work without reuse"). So a window of 5 tokens x 8 experts reads 40 expert weights, though it touches ~25-30 distinct ones (overlap table); the duplicate reads go through
L2 only if the two tokens' blocks happen to run close in time, and the x-fastest dispatch order puts different tokens far apart. Measured launch times (22 / 46 / 54 us for Y = 20 / 40 / 50 gate-up)
scale with the pair count, which is what a bytes-per-pair kernel does.
**Lever:** a dedupe kernel, grid over the window's *distinct* experts (one block per expert row-block), each block reading the expert's weights once and dotting them with every token that
selected it (<= 5 accumulators), as Strata's `*_multi` kernels do. Needs an expert -> token-mask list per layer (the `moe_cache_resolve` pass already walks the ids). Ceiling: pairs/distinct ~ 1.4-1.5x
fewer weight bytes on the 2.67 ms/token of `mul_mat_vec_q_moe`, i.e. up to ~0.8-0.9 ms/token (~7%); less for width 2-3 windows, nothing for single tokens.
Next measurement (partly answered above): how many distinct experts per layer a width-5 window touches (~25-30 of 40 pairs) versus pairs, and what share of `mul_mat_vec_q_moe` time that duplication costs.

**Experiment 3: expert-dedupe MoE kernel (2026-12-13, `LLAMA_MOE_DEDUPE=1`, `mul_mat_vec_q_moe_dd` in `mmvq.cu`, patch at `~/tmp/llama-ab/moe-dedupe-experiment.patch`, reverted):**
one warp per (channel, token) pair as before; a pair whose expert an earlier pair already selected exits at once; the first pair of an expert computes it for *every* token that selected it
(up to 8 accumulators), so the weights come from memory once. `test-backend-ops` MUL_MAT_ID (470 multi-token quantized cases), `_FUSION` and `_SHARED` all pass, so it is numerically right.
In the model (MTP `code`, 3 servers each, interleaved): baseline 77.2 / 78.6 / 84.6 t/s, dedupe **51.9 / 59.1 / 58.2 (-30%)**, average draft depth 3.4 -> 2.9 (the `LLAMA_SPEC_ADAPT` controller
shortens drafts when verification gets slower). **The premise was wrong: `mul_mat_vec_q_moe` at these sizes is not bytes-bound.** Collapsing duplicate pairs halves the warps in flight on the
distinct experts and serialises the sharing tokens inside one warp (up to 5x the dot work per warp, so a long tail), and the dots (Q2_0 especially, compute-bound) did not get cheaper.
The pairs-vs-distinct arithmetic (1.4-1.5x fewer bytes) said nothing about this. Duplicate reads cost ~nothing here, so the +1.7 ms/token routed-expert gap to Strata is not weight-read
duplication; Strata's `native_gu_fused` / `native_down_lds` are faster per launch for other reasons (fused gate+up kernel with one pass, LDS-staged activations; not yet read).

**Strata's expert kernels, read (2026-12-13; `iq_kernels.cu` `native_gu_fused_kernel` ~6970, `native_down_lds_kernel` ~6675).** Also a correction of my type mapping: by grid size, llama's
**gate/up** are the `true` (fusion) launches at grid 10240 (640 rows: IQ3_S 21 / IQ2_S 22 / IQ2_XS 17 / IQ4_NL), 56-125 us per layer at Y = 20-50, and the **down** are the 40960 ones (2560 rows: Q2_0 42, IQ4_NL), 22-54 us.
So the expensive launch is the IQ gate/up, ~2.3x the Q2_0 down for ~2.8x the bytes.
What Strata does differently:
1. **Grouped by expert**: grid.y = the window's distinct experts (`grp_ptr`, `grp_start`, `ent_tok`: the tokens that selected each), grid.x = 32-row tiles; one block (8 warps) per (expert, tile).
2. **Decode once, apply to every token**: a warp takes a gate row and an up row, loads and *decodes the weights into registers once* (`Split<TG>::load`), then `Split<TG>::apply` runs the int8 dot against each of up to 4 tokens'
   activations (`NTC`). The IQ decode (grid gather + sign expansion) is the expensive part of an IQ dot; ggml's `vec_dot_q_cuda` fuses decode and dot, so a token-per-warp kernel decodes the same weights once per token.
3. **Grids staged in LDS**: the IQ2_XXS/XS/S and IQ3_XXS/S lookup tables (and sign masks) are copied into shared memory at block start (`sgrid`), where ggml reads `iq*_grid` from global memory per 8 weights.
4. **Gate and up rows in one warp** (shared activation reads), activations staged in LDS (`sx_raw`), pre-quantised once per layer.
5. Persistent per-card variants (`NT512`, `SUB16_64` for RDNA23: 16-lane sub-warp dual rows), i.e. a lot of tuning.
This also explains the failed dedupe experiment: my kernel merged tokens per expert but still ran `vec_dot_q_cuda` per token (decode repeated), serialised in one warp, and kept the grid in global memory, so it
removed parallelism without removing the decode work. **What to try instead, in order of effort:** (a) stage the IQ grids in LDS in `mul_mat_vec_q_moe` (a small, local change; Strata's `stage_iq*` helpers are the reference);
(b) a decode-once / apply-per-token split for the IQ vec-dots used by the dedupe kernel.

**Experiment 4: IQ lookup tables in LDS (2026-12-13, `LLAMA_MOE_LDSGRID=8`, patch at `~/tmp/llama-ab/moe-ldsgrid-experiment.patch`, reverted):** `mul_mat_vec_q_moe` with the IQ3_S / IQ2_XS / IQ2_S grids copied
into shared memory at block start (grid-parameterised copies of the three vec-dots in `vecdotq.cuh`, 8 rows per block to amortise the copy). `test-backend-ops` MUL_MAT_ID (all 42 iq3_s/iq2_xs/iq2_s cases), `_FUSION`, `_SHARED` pass.
A/B in the model (MTP `code`, 3 servers each, interleaved): baseline 82.6 / 78.5 / 79.5 t/s, LDS grids 79.1 / 77.2 / 77.7: **no gain (-2.7%, inside the spread)**, hit rate and accept rates unchanged.
So the global-memory table gathers are not the cost of the IQ gate/up launches either (the tables are small and stay in L1/L2). Of Strata's differences that leaves: decode once and apply to every token of the group
(`Split<TG>::load` / `apply`), the expert-grouped grid, and gate+up in one warp. Three kernel experiments (dedupe -30%, LDS grids ~0) say the MoE kernels are decode/ALU-bound, so only the decode-once split
would change the arithmetic; it is the large change (a load/apply split of every IQ and Q2_0 vec-dot used for experts).

## Strata decode switches, one off at a time (2026-12-13, `~/tmp/strata-sweep/sweep25.sh`, Strata MTP `strata-swift-iq3_xxs-mtp.json`, `code` prompt, 3 requests per arm, decode t/s median)

Strata on gfx1100 turns on 24 "exact" decode switches, 11 matrix-core prompt/MoE switches and 8-bit hyper-connection weights by default (its start-up log lists them; `docs/STRIX_HALO.md` section 4,
`engine/include/strata/core/gfx11_extra.hpp`). Each arm below changes one in a temp copy of the config. Baselines 112.6 (start) and 105.8 (end): the noise is about +-3-4%.

| arm | median t/s | vs baseline (~109) |
|---|---|---|
| baseline a / b | 112.6 / 105.8 | |
| **all gfx11 defaults off** (`STRATA_GFX11_DEFAULTS=0`, also turns off HC_Q8 and the matrix-core set) | **82.3** | **-25%** |
| `STRATA_SMALL_UNR=0` | 98.7 | -10% |
| `STRATA_LFUSE=0` (fewer launches around the shared expert and KV append) | 100.0 | -8% |
| `STRATA_MMVF_ROWS=0` (4-row BF16 GEMV) | 101.3 | -7% |
| `STRATA_EXPERT_V2=0` (grouped decode experts, IQ3_S / IQ4_NL) | 101.9 | -7% |
| `STRATA_QFUSE=0` | 102.5 | -6% |
| `STRATA_TSUM=0` (single-butterfly warp sums) | 103.3 | -5% |
| `STRATA_GR_Q32_G=1` (default 2) | 103.7 | -5% |
| `STRATA_GR_Q8_PFS=0` | 103.8 | -5% |
| `STRATA_HC_Q8=0` (bf16 HC read) | 105.0 (105.0 / 105.6 / 104.4, tight) | -4% |
| `STRATA_HEAD_MIX_MULTI=0` | 105.4 | -3% |
| `STRATA_EXPDEC=0` | 106.7 | -2% |
| `STRATA_EXPERT_V2K=0` | 107.5 | -2% |

Reading: **no single switch explains Strata's lead; every one is a small win (0-10%, most inside the noise) and together they are 25%** (the bulk-off arm also removes HC_Q8 and the matrix-core set).
That matches the launch-count and kernel-time gaps measured above: Strata's speed is many tuned kernels, not one trick. `STRATA_HC_Q8` is worth ~4% (~0.4 ms/token) in Strata's own kernels, against +1.5% (noise)
for our q8 experiment, so HC precision is a real but small lever. `EXPDEC` / `EXPERT_V2K` (the activation/codebook staging that sits on top of the decode-once expert kernels) are worth ~2% each; the
decode-once grouped architecture they build on is not toggleable (so its value is not measured here; it is the part of `native_gu_fused` we lack).
Hit rate is unchanged by every single switch (87-89%); bulk-off raises it to 92.5% only because a slower engine gets longer windows to adapt.

### What the switch sweep says about the gap, and how to judge a port (2026-12-13)

**The sweep accounts for the gap.** Strata with every gfx11 default off decodes at ~82 t/s on this card, MTP `code` prompt; llama on the same prompt is at ~80 (77-84 across sweeps 21-24). With its defaults on Strata is at ~109.
So the 24 + 11 tuned switches (plus 8-bit HC weights) are worth ~27 t/s, about the whole distance between the two engines. Caveats: the all-off arm also turns off the matrix-core set and HC_Q8, which are not all
decode-relevant, and two different engines landing on the same number does not prove the same causes (llama has its own overheads, e.g. the 13 syncs/token and the host round trip, and some of Strata's switches
may buy things llama already has). But it removes the need for a separate explanation: **llama looks like "Strata minus its per-kernel tuning", and the cache, the miss path and the hit rate are not what separates them.**

**Each switch is a calibration for a port.** Strata's own per-switch loss is what the equivalent work should be worth in llama, so an experiment that moves far less has probably not reproduced what Strata does:

| experiment (llama) | result | Strata's equivalent | reading |
|---|---|---|---|
| q8_0 HC weights, custom `mmvf` kernel | +1.5% (noise) | `STRATA_HC_Q8` off: -4% (tight: 105.0 / 105.6 / 104.4) | We got a quarter to a half of it. Missing: Strata's `gr_*` kernels read the 8-bit weights with their own K split and activation staging; ours is a pair-per-step loop that re-reads the scale and runs at the latency floor. The bytes saved are real, the kernel did not turn them into time. |
| HC as q8_0 through generic `mmvq` (flawed run) | -6% (leaked bf16 copy + extra quantize launch) | same | A wrong kernel and a wrong allocation, not evidence against the idea. |
| IQ grids in LDS (`MOE_LDSGRID`) | ~0% (-2.7%, noise) | `EXPDEC` / `EXPERT_V2K` off: -2% each | Consistent: staging alone was never the lever, Strata's win is small too. |
| dedupe MoE kernel (`MOE_DEDUPE`) | -30% | `EXPERT_V2` (grouped decode experts) off: -7% | Opposite sign: our version removed parallelism and kept the per-token decode; Strata's decodes once per block and applies to the group. A port that is slower than the baseline has the structure wrong. |
| (not run) fewer launches around the shared expert / KV append | | `LFUSE` off: -8% | The next cheapest candidate. |
| (not run) 4-row BF16 GEMV | | `MMVF_ROWS` off: -7% | llama's `mul_mat_vec_f` is 300 launches/token; this is the matching piece. |
| (not run) loop unrolling in the small kernels | | `SMALL_UNR` off: -10% | The largest single switch, and a one-line kind of change in Strata (check what it is before porting). |

Rule of thumb for the next ports: **do the Strata switches first as the specification** (the toggle gives the target gain and the exact behaviour to read), implement the llama side, and A/B against that target; a result far under it means
the port missed something (usually the kernel structure, as in both experiments above), a result near it is done. Each port should be judged against these numbers, not against zero.

## Three-way kernel comparison: llama, Strata with its switches off, Strata with them on (2026-12-13, the same 150-token window, `smtp-off` = `STRATA_GFX11_DEFAULTS=0`)

Per generated token (profiled; the unprofiled decode is llama ~80 t/s = 12.5 ms, Strata off ~82 = 12.2 ms, Strata on ~109 = 9.2 ms):

| | llama | Strata off | Strata on |
|---|---|---|---|
| GPU busy (kernels) | 13.3 ms | 11.7 | 10.0 |
| kernels launched | 1,580 | 1,176 | 1,115 |
| HC (llama: bf16 HC matvecs + `dsv4_hc_*`; Strata `gr_*`) | ~2.8 | 2.00 | 1.49 |
| routed experts + routing | ~3.9 | 2.41 | 2.28 |
| dense matvecs (incl. LM head) | ~4.4 | 3.93 | 3.86 |
| doorbell / plumbing (llama: inside `merge`/`resolve`) | (in experts) | 1.79 | 0.84 |
| norms, elementwise, quant, GDN, attention | ~2.2 | ~1.8 | ~1.9 |

(Strata's on-vs-off kernel deltas: `fetch_blobs_kernel` 1.01 -> 0.07 ms/token (-0.94), `native_mmvq_multi` 2.33 -> 0.59 replaced by `rdna_kq` / `rdna_q6k` in the on build, the gr_* family 2.00 -> 1.49 with launches 153 -> 109,
`native_gu_multi` + `native_down_multi` -> `native_gu_fused`; the dense total does not change, so the switches' 1.7 ms of kernel time is plumbing (0.95) and HC (0.5) and the rest.)

**What this says about where llama is still slow**
1. **Routed experts are structural, not tuning.** Strata *with every switch off* is already at 2.41 ms/token (and 2.28 on) against llama's ~3.9: its grouped decode-once expert kernels (`native_gu_multi` / `native_down_multi` exist in the off build too) are the whole difference. This is the ~1.5 ms/token item, and the LDS-grid and dedupe experiments did not touch it because neither decodes once.
2. **HC is half structure, half tuning.** llama ~2.8 vs Strata off 2.00 (structure: Strata's read is 3 kernels per module `gr_norm_split` / `gr_down_staged` / `gr_up_multi`, llama's is norm + 2-3 bf16 matvecs + `dsv4_hc_pre/post` with ~300 launches/token) and Strata on 1.49 (8-bit weights, `gr_*_q8`, the K split: -0.5). Our q8 experiment attacks only the second part.
3. **Dense matvecs: ~+0.5 ms/token, not a switch effect** (3.93 off / 3.86 on vs ~4.4); the dense path is the same total in both Strata builds, so this is kernel quality (and the 248K LM head, 0.9-1.1 ms/token in both engines), not fusion.
4. **Plumbing is the visible effect of the switches** (1.79 -> 0.84): the miss/doorbell machinery (`fetch_blobs`, copies) is cheap in the tuned build. llama pays the equivalent inside `moe_weighted_reduction_merge` / `moe_cache_resolve` (0.9 ms/token, kernel time only) plus the host gaps.
5. **Host gaps are on top of the kernel time**: ~4.8 ms/token idle in Strata's profiled window against ~10.4 in llama's (profiling inflates llama's; the unprofiled gap is ~2-3 ms/token: the token-boundary round trip and the 13 syncs).
Rough budget to Strata-on (~3.3 ms/token of busy time): experts 1.0-1.6, HC 1.3, dense 0.5, other 0.3 (sum ~3.1-3.7); the host-gap part (~1.5-2 ms/token) is separate.

**Caveat on the sweep table**: `STRATA_SMALL_UNR` has no HIP effect on this card (`mmvf_fast_bit()` returns 0 under `__HIPCC__`; bit 1 needs `q4_opt_enabled`), so its -10% was noise: single-arm deltas of 5-10% are ordering hints only (samples within an arm span 95-119 t/s); the all-off arm (-25%) and the profile comparison above are the reliable numbers.

## Open

0. ~~Overlap the swap uploads with the next graph~~ already done (own stream); the profiled gap is mostly the profiler's own overhead. First, an unprofiled measure of the GPU idle time at the token boundary.
0b. **Feed the sampled token back on the device.** (needs the server to submit decode N+1 before it has read token N: the loop, stop conditions and grammar all decide on the host; a large change for <= ~0.4 ms/token) (Measured: 0.94 ms/token of gaps left in the profiled run, see above.) The lever is feeding the sampled token back on the device (no host round trip per token, as Strata does) instead of reading it back and uploading it. (Done: what the host does, see the perf section: nothing, it waits; and the 13-syncs idea, refuted just above.) Original text: what does the host do between the logits D2H and the next input H2D?** ~0.8-1.3 ms per token; backend sampling takes ~0.45 of it (A/B above). perf the server's
   main thread across a decode; check sampling (`--backend-sampling` / backend samplers, the top-k/top-p/min-p chain over the
   248K vocab on the CPU), the server loop (slot update, JSON/SSE, detokenize) and whatever the extra D2H->D2H gap is.
1. ~~Read the doorbell kernels~~ done, see "The CPU path, as read".
2. ~~Microbenchmark the same `vec_dot` calls~~ done. ~~4-row Q2_0 dot~~ tried, no gain. A cheaper unpack (or a repacked layout)
   is the only kernel route left; low value (<= ~10% of a doorbell's gate/up time) until the overhead is understood.
3. **Time one doorbell with no GPU work running**, for 1, 4 and 7 threads and 1-8 experts, to separate the wake-up and
   sync latency from the kernel time and to measure the true per-byte rate (a microbenchmark of the same kernels).
4. **Split by quant type**: what share of the bytes are IQ3_XXS, IQ4_NL, Q6_K etc., and the GB/s of each.
5. **What does Strata's CPU path reach?** Its doorbell-equivalent is ~0 stall per token; check whether it computes the
   misses faster, or hides them (it reads PCIe in place beside the CPU work).
6. Only if 2-4 find headroom: the overlap experiment (split misses between CPU and PCIe within one layer).

## Log

- 2026-12-13: Strata switch sweep: all gfx11 defaults off -25%; single switches each 2-10% (SMALL_UNR, LFUSE, MMVF_ROWS, EXPERT_V2 largest); HC_Q8 ~4%. Death by a thousand tuned kernels.
- 2026-12-13: IQ grids in LDS for the MoE kernel: no gain (-2.7%, noise). Reverted, patch kept. Remaining difference to Strata's expert kernels: decode once / apply per token.
- 2026-12-13: expert-dedupe MoE kernel: correct but -30% (premise "bytes-bound with duplicate reads" is wrong; the kernel is compute/latency-bound at these sizes). Reverted, patch kept.
- 2026-12-13: q8_0 HC weights through a custom mmvf kernel (fixed A/B): +1.5%, noise; the earlier -6% was a flawed experiment (leaked bf16 copy + generic mmvq). Reverted, patch kept.
- 2026-12-13: HC projections as q8_0 weights: ~6% slower (extra quantize launch per matvec, already bandwidth-bound in bf16); reverted. The lever is fusion, not precision.
- 2026-12-13: current-build MTP profile pair: llama 13.3 ms/token of kernels vs Strata 10.0; 1,580 vs 1,115 launches/token; hit rate 96.3 vs 94.5% (rows). The gap is kernel work + launches + host gaps, not the cache.
- 2026-12-13: hit rate on one basis (rows): MTP llama 88.4 vs Strata 88.6 (re-run; the 94.5 was stale), no-spec 91.3-92.0 vs 91.2. Hit rate is not the MTP gap (104 vs ~80 t/s).
- 2026-12-12: MTP expert overlap by depth (~38% adjacent, 0.24 vs token 0 at depth 4); half-life 128..16 no effect; swap floor 0..3 no gain (reverted); Strata swaps ~40/window.
- 2026-12-12: MTP: exposed doorbell wait 1.33 ms/token (4.6 ms of a 41.6 ms round, 11%); backend sampling no effect; hit rate 83-87% vs Strata's 94.5%.
- 2026-12-12: refuted: 13 syncs/token (9 are no-ops under 2 us). Strata has no per-token host round trip; llama's one costs ~0.4 ms/token after backend sampling (estimate).
- 2026-12-12: live GPU-wait counter: 0.69-0.78 ms/token at 50.5 t/s (~3.5% of a token): the cap on what the miss path can cost.
- 2026-12-12: perf of the main thread: 96% in the HSA busy-wait, <1% llama code; doorbell 126 us each (2.2 rows); 13 syncs per token vs 2.3 in Strata is the suspect for the remaining ~0.4 ms.
- 2026-12-12: `--backend-sampling` +1.1 t/s (0.45 ms/token), reasoning budget disables it silently; hit rate 91.7% = Strata's; decode 49.4 vs 54.4.
- 2026-12-11: Strata check. The >= 200 us GPU gaps attributed to doorbells are per-token D2H->H2D host round trips (150 per 150 tokens,
  0.83 ms each) and D2H->D2H (109, 0.44 ms/token); Strata has none. The CPU miss path is not the 1.2 ms/token item.
- 2026-12-11: 4-row Q2_0 dot with shared sum(y): -6% on 1 thread, +70% slower on 7. Dropped.
- 2026-12-11: vec_dot microbenchmark: kernels alone 48-56 GB/s on 7 threads (70-78% of the ceiling); Q2_0 compute bound, IQ4_NL
  nearly bandwidth bound; the doorbell's measured time is ~30% over kernel time for Q2_0. First hypothesis (per-call overhead) refuted.
- 2026-12-11: bandwidth test above. DRAM ceiling 72 GB/s, shared by CPU reads and uploads; doorbell kernels at ~47% of it.

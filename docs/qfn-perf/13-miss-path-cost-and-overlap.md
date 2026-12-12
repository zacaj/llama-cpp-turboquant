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

## Open

1. **Read the doorbell kernels** (`src/llama-moe-cache-fork.cpp` around the `run(n, fn)` helpers and the gate/up and down
   workers; the dot kernels in `ggml/src/ggml-cpu/`): how rows are split over threads, what the inner loop costs per byte.
2. **Time one doorbell with no GPU work running**, for 1, 4 and 7 threads and 1-8 experts, to separate the wake-up and
   sync latency from the kernel time and to measure the true per-byte rate (a microbenchmark of the same kernels).
3. **Split by quant type**: what share of the bytes are IQ3_XXS, IQ4_NL, Q6_K etc., and the GB/s of each.
4. **What does Strata's CPU path reach?** Its doorbell-equivalent is ~0 stall per token; check whether it computes the
   misses faster, or hides them (it reads PCIe in place beside the CPU work).
5. Only if 1-3 find headroom: the overlap experiment (split misses between CPU and PCIe within one layer).

## Log

- 2026-12-11: bandwidth test above. DRAM ceiling 72 GB/s, shared by CPU reads and uploads; doorbell kernels at ~47% of it.

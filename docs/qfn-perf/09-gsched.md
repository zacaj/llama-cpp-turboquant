# 09 — gsched: a GPU-scheduled executor beside the stock scheduler

> **Hindsight (2026-12-02):** the premise was superseded as this doc already says, but **two things
> from it landed and are live**: async scheduler inputs + resident PLE (**+3.5%**), and the `gsched`
> worktree itself, which is where all the later dispatch instrumentation lives
> (`LLAMA_GRAPH_STRUCT`, `LLAMA_UNFUSED_LOG`, phase A). The ~1.7 ms/token of pre-launch host time
> this doc chased is down to ~0.6 ms, and [doc 11](11-kernel-dispatch.md) showed host time was never
> the main cost anyway. See [00-STATE](00-STATE.md).

Status: **premise superseded** (2026-11-30). A skeleton was built (branch `gsched`, worktree `~/bin/llama.cpp-gsched`), and it
showed the QFN decode graph is only **2 splits**: the CPU PLE lookup, then one GPU split. The fork's moe-cache already
uses a doorbell inside the GPU graph (`MOE_CACHE_LOOKUP` publishes and rings `DB_SEQ`, `MOE_CACHE_MERGE` spin-waits on
`DB_DONE`, ggml-cuda/moe-cache.cu). So there are no mid-graph CPU↔GPU splits for a new executor to remove; doc 01's
50-split profile predates that. The design below is kept for reference.

## What the remaining host time actually is (2026-11-30)

TEMP probes (`LLAMA_TPROBE=1`, gsched worktree), no drafting, single-token decode. All of it is serial host work
**before the graph launches**, so the GPU sits idle for it:

| per decode, µs | before | after | fix |
|---|---|---|---|
| moe-cache `before_compute` (sync, read the GPU's lookup logs, replay them into the LRU, swaps, eviction order, upload victims) | ~560 | ~505 | next: run it one token behind, off the critical path |
| split 0, CPU `GET_ROWS` of the PLE table | ~520 | ~0 | the table is lazily mmapped: page faults on ~16–40 rows per token. `--lazy-mode off` keeps it resident (+27 GiB RAM) |
| split 1 input uploads (15 tiny inputs, each a full stream sync + blocking copy) | ~530 | ~200 | `GGML_SCHED_ASYNC_INPUTS=1`: async uploads, one wait per split. Packing them into one would save most of the rest |
| graph launch | ~150 | ~150 | |

Result: ~46.1 → ~47.7 t/s median (+3.5%), interleaved A/B, 12 windows per arm. Greedy output unchanged (MTP, 6 requests).

**PLE I/O, Strata comparison:** Strata reads the same table from the same GGUF (320M rows × ~90 B). Its `--ple-io ram`
mlocks it; `direct` (its default) does unbuffered SSD reads on an I/O thread (probe: 122K rows/s; 16 rows a token),
overlapped with the GPU. Measured both here: no difference within noise (none: code 57.1 vs 57.1; MTP: code 98.7 vs
98.1), so the QFN Strata configs now use `direct`. **TODO (after the prompt-processing work):** a Strata-style async
direct reader for llama's PLE rows (fetch right after sampling, on an I/O thread) to drop the 27 GiB resident table.

## Why

From the gap analysis (README, doc 07, doc 08):

| Mode | llama vs Strata gap | Share that is host sync / round-trips |
|---|---|---|
| No drafting | ~4.5 ms/token | ~2.1 ms in ≥10 µs gaps (~40 syncs/token); ~1.5 ms likely recoverable |
| MTP | ~9 ms/round | ~80–100% (host time between phases: llama 7–10 ms/round, Strata ~0.3) |

Two layers:
- **Inside a decode:** the backend scheduler syncs at every CPU↔GPU split; the MoE-cache misses add ~40 handoffs per token. This affects both modes (the MTP verify step is a target decode). **gsched addresses this.**
- **Between decodes:** sample → draft → accept/rollback → nextn copy → verify. MTP only. This lives in `common/speculative.cpp` and the server, and needs a separate effort (a device-resident spec round). gsched doesn't touch it.

The two efforts are independent. The in-decode work also speeds up MTP verify; the round work doesn't help no-drafting.

## Goals / non-goals

- Run **in parallel** with the stock `ggml_backend_sched`, selected per context (env/cparam). The stock path stays unchanged and is the default.
- **No model-file changes.** Models build graphs through `llm_graph_context`; the MoE hook point is the shared `build_moe_ffn` in `src/llama-graph.cpp`.
- **Unsupported graph → clean abort**, e.g. `gsched: <reason>; run this model with the stock scheduler`. No fallback machinery.
- Reuse everything not directly about backend execution (graph splitting, backend assignment, allocation).
- **The stock `llama-moe-cache` is not supported under gsched.** gsched brings its own expert residency and handoff. Stock moe-cache stays with the stock scheduler.

## Stock scheduler layout (`ggml/src/ggml-backend.cpp`)

| Part | Lines (approx.) | gsched |
|---|---|---|
| structs `ggml_backend_sched`, `_split` | 1175–1265 | share (move into an internal header) |
| `ggml_backend_sched_split_graph` (backend assignment, splits) | 1483–2030 | **reuse** |
| `alloc_splits`, `reserve`, `alloc_graph` | 2032–2470 | **reuse**, plus a buffer-type hook for split-boundary tensors |
| `copy_input`, `prefetch_inputs`, `compute_splits` | 2100–2300 | **replace** |

All the host blocking is in `compute_splits`: event/backend synchronize on backend switches, host-driven input copies, and the `sched_copy_experts` callback inside `copy_input`.

### Code organisation

- **Move, don't copy:** extract the structs and the planner/allocator into `ggml/src/ggml-backend-sched-impl.h` (drop the `static`s). Stock behaviour is unchanged. Upstream planner fixes still land in the same functions, so we get them without porting.
- If something must be copied instead (because it's tangled with dispatch), leave a `// gsched: copied to <file>, port changes` note on the stock version.
- **New:** `ggml/src/ggml-backend-gsched.cpp`, a HIP/CUDA side under `ggml-cuda/` (ring/wait/publish kernels, the doorbell MoE op), and a small selection shim in `llama_context` (`sched_new`, `graph_slot_switch`, `graph_compute`).
- The `llama_context` shim is the main rebase-friction point; keep it to a thin interface: alloc, compute_async, synchronize, set callbacks, get tensor backend.

## Reference design: the doorbell (Strata / Project Maya)

Same code in both projects: Strata `engine/src/core/layer.cpp` (`moe_route`, `doorbell_*`), `core/session.cpp` (`session_capture_token`), `kernels/cuda/elementwise.cu`; Maya `src/core/layer.cpp`, `src/core/graph.cpp`.

Per MoE layer, on a single GPU stream:
1. The router computes `ids`/`weights`. A **publish** kernel writes `x`, `ids`, `weights` into *mapped pinned* host memory (`cudaHostAllocMapped`; no memcpy). Then a **ring** kernel increments `seq`. The ring is last, so stream order guarantees the data is in place once the ring is visible.
2. **CPU pool:** workers spin on `seq`, compute the miss experts, write the outputs to mapped pinned memory, then set `flag = seq`.
3. **GPU, without waiting:** runs the shared expert and the cache-hit experts (`moe_hit_select`, `moe_hit_grouped`).
4. **Wait:** a 1-thread kernel spins until `flag == seq`. Then `copy_from_mapped` (a kernel), add the hit outputs, then the post-layer part.
5. **The whole token is captured as one graph and replayed.** The host submits once per token and never syncs mid-token.

### Gotchas recorded there (adopt as rules)

- **RDNA visibility:** a plain store to mapped memory can stay in L2 until the stream syncs (0/100 rings seen). The ring needs a `volatile` store with `__threadfence_system()` before **and** after (HIP).
- **No native wait:** `hipStreamWaitValue32` (~13 µs) was unreliable with multiple streams. Use a spin-kernel wait (~20 µs).
- **Bounded waits:** a wait times out and reports an error; an unbounded spin turns a protocol bug into a hang.
- **Kernel copies, not copy-engine nodes:** copy-engine nodes split submissions (measured 67 flushes/token on WDDM).
- **Replay-safe ring:** read `seq` and increment it in the kernel. A captured literal rings the same value forever.
- CPU pool: spin briefly after the last job, then sleep (Maya `hy4_tp.cpp`: ~5 ms).

## gsched design

| Stock | gsched |
|---|---|
| GPU split → host sync → CPU split on the calling thread → copy back → GPU split | doorbell MoE op inside the GPU stream; CPU work runs in a pool triggered by the ring |
| split inputs copied by the host | boundary tensors allocated from a **mapped pinned** buffer type, so nothing is copied |
| one host dispatch per split | the GPU stream is captured once per graph shape and replayed |

### The doorbell MoE op

A new op (or a small op group) emitted by `build_moe_ffn` when gsched is active: route → publish/ring → hit experts (GPU) → wait → combine.

- The hit/miss decision and expert residency are ours, modelled on Strata. This replaces `llama-moe-cache` under gsched.
- Host expert weights are read directly by the CPU pool. They are no longer a CPU split the scheduler sees.

### Scheduler scope, v1

- Accept graphs whose only CPU-side work is the doorbell pool, i.e. every op assigned to the GPU apart from inputs.
- Anything else aborts with the stock-scheduler message.
- Widen later only if needed.

### Bring-up mode: all misses over PCIe (no CPU)

For early development, misses are not computed on the CPU. They stay in mapped pinned host memory and the GPU expert kernel reads them directly (zero-copy). The graph is then all-GPU, with no doorbell and no pool, so v1's "abort on any CPU split" rule still holds while running QFN end to end.

- **Not a target.** Each miss moves the whole expert over PCIe (~20–25 GB/s practical vs ~800 GB/s VRAM). Added ms/token ≈ misses/token × expert bytes ÷ ~22 GB/s. Expected to be slower than today at ~84% hit rate.
- It validates capture/replay, residency and hit/miss selection with deterministic timing. Step 3 later swaps "read from host" for "CPU pool computes it" without changing the graph shape (route → hits → misses → combine).
- Check early: mapped-memory read bandwidth under HIP on this card, coherent vs `hipHostMallocNonCoherent` (Strata `hy4flash/run/bw_test.hip.cpp` may already measure it).

**Matching Strata baseline:** Strata already supports this. `--pcie-frac` is the share of each layer's missed experts the GPU reads over PCIe from the pinned arena, with the CPU computing the rest (`program/generate.cpp`; auto-tuned by default on gfx1100). `--pcie-mode direct` is zero-copy reads; `kernel`/`dma` stage the blobs into VRAM on the device first (`core/verify.cpp`, `fetch_blobs`).
- gsched all-PCIe vs Strata `--pcie-frac 1 --pcie-mode direct`: engine comparison with **no CPU on either side**, so it isolates GPU kernels plus scheduling.
- Strata `--pcie-frac 1` vs Strata auto: what its CPU overlap is worth here, i.e. the upside of step 3.
- To verify: whether Strata still runs an (empty) doorbell ring/wait at frac 1. (Checked: `--pcie-frac` does apply to plain non-spec decode; the engine log reports "N more read by the GPU over PCIe".)

**Measured (2026-11-30)**, parallel 1, temp 0.8, median of 3, 600 tokens (`bench/pcie.sh`, `logs/pcie.out`):

| tok/s | p50 | code | prose |
|---|---|---|---|
| Strata none, auto | (crashed: VRAM-pressure abort in 68K prefill; 50.3 earlier) | 57.7 | 58.5 |
| Strata none, PCIe only | 32.4 | 41.5 | 32.5 |
| Strata MTP, auto | 99.9 | 97.9 | 80.2 |
| Strata MTP, PCIe only | 64.4 | 73.4 | 67.1 |
| llama none (doc 08) | 40.5 | 44.6 | 46.2 |
| llama MTP (doc 08) | 68.9 | 75.6 | 57.0 |

- CPU-computed misses are worth ~1.4–1.8× to Strata without drafting and ~1.2–1.5× with MTP. Strata on PCIe only is at or slightly below llama with CPU experts.
- Strata's own startup probe: "CPU pool takes 46 µs per missed expert (37.6 GB/s of expert bytes), the link 27.1 GB/s → pcie_frac 0.30". The CPU outruns the link, so auto sends ~30% of misses over PCIe and computes the rest on the CPU, both in parallel. Step 5 should split the same way.
- The PCIe share of routed experts was 4.5–24% per request; prose suffers most.
- So gsched bring-up (PCIe only) will regress against today's llama. Compare it to Strata on PCIe only, and expect the real gain only at step 5.

## Plan

1. **Header extraction:** structs and planner into `ggml-backend-sched-impl.h`. Check the build and that greedy output is unchanged.
2. **gsched skeleton:** selection shim, plus an executor that runs all-GPU graphs with capture and replay. Abort on CPU splits. Measure the no-MoE-offload case (should match stock or beat it slightly).
3. **MoE op and expert residency, bring-up mode:** in `build_moe_ffn`, for QFN first; misses read over PCIe as above. Compare against Strata at `--pcie-frac 1 --pcie-mode direct`.
4. **Doorbell primitives:** publish/ring/wait kernels, mapped-pinned buffer type, CPU pool. Add a standalone round-trip latency test, as in Strata's `tests/hip/handoff`.
5. **Switch misses to the CPU pool** (same graph shape). Compare against Strata auto.
6. **Measure:** ms per token with no drafting (target ≈ Strata's 18 ms on code), then ms per verify round under MTP.
7. Separately, later: the device-resident MTP round (between decodes).

## Open questions

- Graph capture under HIP with the fork's existing per-slot graph reuse (`gslots`): capture per slot, or re-capture when the shape changes?
- Prefill: the doorbell targets single-token and small-window decode. Prefill likely stays on the stock scheduler (Strata batches the CPU experts per chunk with a different path). Does selection happen per ubatch size?
- Which CPU expert kernels to use in the pool: ggml-cpu's `mul_mat_id`, or ports of Strata's `hy4_cpu_experts`.

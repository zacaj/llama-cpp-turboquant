# 07 — Speculative round structure: host-driven loop vs device-resident round

> **Status (hindsight, 2026-12-02): the central premise is REFUTED. The MTP gap is not host
> handoffs.** [Doc 11](11-kernel-dispatch.md) measured the round under one consistent method and
> found **9.5 ms/round of dead GPU time between dispatches** — 2,462 gaps of 2–5 µs, one in front of
> almost every kernel — against only ~0.8 ms in gaps ≥ 50 µs. The "7–10 ms of host handoffs" below
> came from `LLAMA_SPEC_PHASES` timers that **averaged prefill iterations in** (see doc 10's caveat);
> a verify decode's real host time is <1 ms. This doc's own open question at the bottom — "llama's
> per-round GPU idle under the *same* rocprof setup" — is what caught it.
>
> Consequently the "Options → 1. Device-resident spec round (the real fix, large)" is **not** the real
> fix, and the whole A–D plan in [doc 10](10-device-resident-round.md) is shelved. Phase A was built
> twice (here as `LLAMA_MTP_CHAIN`, again in doc 11) and is a null result both times: llama's draft
> is already at parity with Strata (0.68 ms GPU per step vs Strata's 0.90).
>
> **Still valid and valuable here:** the three ggml scheduler findings under "behaviour this
> uncovered" (full sync before every host input copy; copy slots not rotating on graph reuse;
> `tok_embd` always on the CPU) — the first of those became the landed async-inputs change in
> [09](09-gsched.md). The per-width graph slots row in the experiments table also landed. And Strata's
> round structure, documented here, is still the best description of it we have.

**Cost:** most of the MTP-drafting gap. llama's round is ~45 ms (its own timers), Strata's is ~27.5 ms (unprofiled).
Under rocprof, Strata spends **~0.3 ms** of host time per round between GPU phases; llama spends roughly **7–10 ms**.

Measured 2026-11-29, 7900 XT, same model and prompts as the README, temp 0.8, no-thinking code/prose prompts.

## Where the round goes

**Strata**, from rocprofv3 (kernel trace, 86 rounds, medians; profiled numbers run ~15–20% high):

| verify width | rounds | draft (GPU) | draft → verify gap | verify (GPU) | between rounds |
|---|---|---|---|---|---|
| 1 | 22 | 1.36 ms (1 step) | 0.82 ms | 22.9 ms | 0.08 ms |
| 2 | 14 | 2.36 ms (2 steps) | 0.24 ms | 26.3 ms | 0.08 ms |
| 3 | 10 | 3.33 ms (3 steps) | 0.22 ms | 28.0 ms | 0.09 ms |
| 4 | 40 | 3.29 ms (3 steps) | 0.21 ms | 29.6 ms | 0.08 ms |

**llama** (`LLAMA_SPEC_PHASES` / `LLAMA_DECODE_TIMING` host timers, after the per-width graph slots fix):

| phase | per round |
|---|---|
| verify (GPU) | ~28–33 ms |
| target submit (host) | 3.7 ms (5.4 ms before graph slots) |
| draft | ~3.7 ms (~1.1–1.25 ms per step) |
| sampling on the CPU | ~1 ms (0.32 ms × ~3) |
| post-decode | ~1 ms |
| `spec_process` | ~0.5 ms |
| HIP graph re-capture when the KV view grows | ~0.9 ms on average (~13% of verifies) |

The GPU work is about the same in both engines:

- **Draft:** ~1.1 ms per MTP step in both.
- **Verify:** Strata ~29.6 ms at width 4, llama ~28–33 ms. llama verifies up to 5 tokens, Strata up to 4.

The difference is the host-driven handoffs between GPU phases: llama has ~10 per round, each costing 0.3–1 ms. Strata
has almost none.

## How Strata's round is built

From the kernel trace and engine/src (read in part, so the details are "likely" rather than verified):

1. **Few big captured graphs per round, and the GPU reads its own inputs.** The per-round metadata (positions, step,
   ids) is one small pinned block. The GPU pulls it in with `copy_i32_from_mapped_kernel`, so there is no host→device
   copy per input.
2. **Flags in pinned memory instead of stream syncs.**
   - CPU experts run while the verify graph spins on host flags: `wait_flag_ge_kernel`, ~144 per round.
   - The host waits by spinning on pinned ints (engine/src/program/generate.cpp ~15190–15212), not with
     `hipStreamSynchronize`.
3. **Sampling and drafting on the device, chained.**
   - The draft runs `sampler_greedy_kernel` → `mtp_select_kernel` → `embed_rows_kernel` for each step, so tokens never
     go back to the host mid-round.
   - The drafter has its own high-priority stream. The previous window's commit runs beside the draft rather than in
     front of it (engine/src/core/mtp.cpp ~623–628; that comment reports draft 5.8 → 3.5 ms on an R9700).

The host is mostly off the critical path: it writes a few ints, launches, and watches a flag.

In llama, the host owns the loop. Each round has several phases:

- target verify
- CPU sampling and accept
- output copies
- each draft step

Every phase goes through the ggml scheduler: graph reuse or build, input copies, launch, then
`hipStreamSynchronize`. Each step is reasonable on its own, but the handoffs are serial and add up. **Speeding up the
steps one at a time cannot reach Strata's ~0.3 ms; only removing the handoffs can.**

## Experiments this round

| change | result | status |
|---|---|---|
| per-width graph slots (one scheduler per verify width ≤ 8) | graph build 1.6 → 0.12 ms per verify, +4–6% tok/s, greedy output identical | **committed** `0b0dc26b9` |
| mmvq MUL_MAT_ID table 4 → 5 tokens for RDNA3 (IQ2/IQ3/Q4_K–Q6_K) | KLD 0.0135 (clean), tok/s flat | not worth keeping |
| device-side MTP draft chaining (`LLAMA_MTP_CHAIN`): argmax, hidden state and top-k probability stay on the device | see below | TEMP, shelved |
| GPU copy of `tok_embd` for the chained steps (`LLAMA_MTP_GPU_EMBD=1`, +417 MiB) | −70 µs per step | TEMP |
| upstream `--backend-sampling` (E128 server; top-p 1.0 so the whole chain is on the GPU, because ROCm lacks ARGSORT for top-p) | within noise (ps 47.2/46.8 → 45.0/45.8, code 46.6/45.7 → 47.1/47.4) | no gain: removing one host dependency alone doesn't let the next step queue early |
| forced scheduler pipeline mode for the draft context, plus one graph slot per chained step (`LLAMA_MTP_PIPELINE=1`) | chained step host time 1250 → ~250 µs, but tok/s unchanged (noise) | TEMP |

### Why chaining did not help

The draft is GPU-bound at ~1.1 ms per step. The host waits being removed were already overlapping with that GPU time.
With chaining, the steps queue in ~250 µs each and the final sync waits ~3.5 ms, so the draft takes about as long as
before. It is the same structure Strata uses for the draft, but llama's draft wasn't where the time was being lost.

### ggml scheduler behaviour this uncovered (generic, not QFN-specific)

1. **Full sync before every host input copy.** `ggml_backend_sched_copy_input` (ggml/src/ggml-backend.cpp) calls
   `ggml_backend_synchronize` on the split's backend before copying any `GGML_TENSOR_FLAG_INPUT` tensor
   (`inp_pos`, KV idxs, kq_mask, out_ids, …), unless the scheduler has per-copy events. It only has those in pipeline
   mode, and llama enables that only for multi-GPU layer splits. So on one GPU, **every graph with host inputs waits
   for the GPU to drain** before it can start uploading. This is a large part of llama's 3.7 ms target submit, and of
   the ~30 µs syncs around each small upload (~6 per draft step).
2. **Copy slots rotate only on `ggml_backend_sched_alloc_graph`.** A reused graph keeps the same `cur_copy`. Even in
   pipeline mode, back-to-back reused graphs therefore share one event and wait on each other.
3. **`tok_embd` is always on the CPU** (`dev_input = cpu_dev`, src/llama-model.cpp:1832). Any graph that embeds a
   token id produced on the GPU gets a CPU split and a sync.

## Options

1. **Device-resident spec round (the real fix, large).** Restructure the speculative loop the way Strata does:
   - fixed-shape captured verify and draft graphs;
   - accept and sampling on the device;
   - inputs read from a pinned meta block;
   - pinned-flag handshakes instead of stream syncs;
   - the ggml scheduler kept out of the hot loop.

   Likely helps every MTP model, though not upstream-friendly as a whole. Combines naturally with
   [01](01-moe-cache-host-roundtrips.md) (device-side expert lookup) and [06](06-split-window.md).
2. **Incremental (a few ms, not ~10).**
   - Event-based or async host input copies in the scheduler on a single GPU, which removes the full sync per input.
     This is generic and could go upstream.
   - Rotating copies on graph reuse.
   - Trimming the target submit.
   - Padding the KV view to stop re-captures (~0.9 ms).
   - GPU-side sampling for the verify accept.

## Open questions

- llama's per-round GPU idle total under the *same* rocprof setup (from the `p1-LM` profile), to confirm the
  7–10 ms with the same method as Strata's 0.3 ms.
- Verify kernels at equal width: llama at 4 tokens vs Strata at 4. Whatever the round structure doesn't explain sits
  here.
- Determinism: the chained-draft greedy check differed in 1 of 3 runs. This is unexplained, and so far it has only
  been seen with chaining on.

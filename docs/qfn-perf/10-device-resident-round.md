# 10 — Scoping a device-resident MTP round

> **Re-test (2026-12-06, [doc 12](12-moe-cache-misses-and-vram.md)):** phase A re-applied on the current build is
> greedy-identical and about −4%. The ≥200 µs gaps the phase plan targeted are CPU-computed expert-cache misses
> (~229 µs per doorbell), so this stays shelved.
>
> **Status (hindsight, 2026-12-02): SHELVED. Phase A was built and is a null result; the premise is
> refuted.** [Doc 11](11-kernel-dispatch.md) found the MTP gap is per-dispatch dead time inside the
> graphs (9.5 ms/round), not the phase-boundary idle this doc scopes. The phase table below totals
> ~2.8 ms/round of host-attributable idle, and A–D together are worth **~0.7 ms/round** — against a
> ~7 ms gap. Phase A (device draft chain + `LLAMA_GRAPH_SLOTS_MTP` + `LLAMA_MTP_GPU_EMBD`) is
> *correct* (greedy-identical) and changes ms/round not at all, because llama's draft is already at
> parity with Strata's.
>
> **Keep from this doc:** (a) the two prerequisites phase A turned up — **one graph slot per chained
> step** (plain reuse corrupts draft position 3+, and probably explains doc 07's "greedy differed in
> 1 of 3 runs"), and **`tok_embd` on the device** (host step time 1.1 ms → 47 µs); (b) the
> `CLOCK_MONOTONIC` vs `_RAW` warning; (c) the note that `LLAMA_SPEC_PHASES` averages prefill in,
> which is what invalidated doc 07's host-time numbers; (d) the description of Strata's round.

Status: **scoping** (2026-11-30). Nothing built. Follows [07](07-spec-round-structure.md) (round structure) and
[09](09-gsched.md) (single-decode host prologue, now ~0.6 ms).

## Step 1 result (2026-11-30): the premise holds

Phase trace (`LLAMA_SPEC_TRACE=<file>`, `common/spec-trace.h`, TEMP marks in the server loop and the MTP drafter),
lined up with rocprofv3 (both `CLOCK_MONOTONIC`: marks land 0–1 µs before the HIP call they precede), and GPU idle
≥ 50 µs assigned to the host phase it falls in. Script: `phasegaps.py` (scratch). `prof-mtp5`, 68 rounds, 43 ms/round
under the profiler, idle ≥ 50 µs 4.07 ms/round; **~2.8 ms/round in steady state** (phase intervals > 10× their median
dropped: the first round still carries the prompt tail, e.g. one 63 ms batch-build interval that averaged out to
"0.5 ms/round"):

| phase | idle µs/round | removed by |
|---|---|---|
| verify submit (prologue, `before_compute`, input copies) | 715 | D (partly) |
| draft step: graph done → sampled (sync, read-back, CPU top-k) | 530 | A |
| CPU sampling + accept of the verify rows | 354 | C |
| draft step submit | 345 | A |
| catch-up decode submit | 274 | B |
| verify: in-graph and read-back after the last kernel | 247 | — |
| `process()` setup, accept bookkeeping, etc. | ~270 | B/D |

Not in the table: one wrong turn worth avoiding. rocprofv3 is **not** `CLOCK_MONOTONIC_RAW`; trying RAW put the whole
host side 0.63 s off and blamed the verify for the idle.

## What a round costs now

Measured on `gsched` @ `0610066f4` (async inputs + moe-cache off the pre-launch path), `--lazy-mode off`, MTP
`args-mtp68k`, rocprofv3, 150-token window, ~63 rounds (mean accepted length 2.38):

| per round | |
|---|---|
| GPU idle in gaps ≥ 200 µs | ~3.75 ms |
| GPU idle in gaps 50–200 µs | ~1.1 ms |
| host time outside HIP calls | ~2.6 ms |
| `hipStreamSynchronize` / `hipMemcpyAsync` calls | ~57 / ~170 |
| `hipGraphInstantiate` | 0 (capture is healthy; doc 07's re-capture item is gone) |

Where the big gaps are (the kernel before → after each gap ≥ 200 µs):
- the end of the target verify graph (`dsv4_hc_post`) → the next copy: CPU sampling + accept;
- the end of each draft step's graph (`k_set_rows`) → its read-back copy: the CPU top-k + `p_min` check, next batch;
- copy → copy with syncs in between: per-phase input uploads and output read-backs.

For scale: llama MTP code 75.6 t/s vs Strata 97.0 (README) is ~31.7 vs ~24.7 ms per 2.4-token round, ~7 ms/round. The
~4.8 ms of idle is most of it; doc 07 found the verify and draft GPU time about equal. **Expected gain of a fully
device-resident round: ~4–4.5 ms/round, ~10–14% on MTP.**

Caveat: the server's `LLAMA_SPEC_PHASES` timers average over prefill iterations too (prefill ubatches have
millisecond submits), which inflated doc 07's "target submit 3.7 ms". A verify decode's own host time is <1 ms now
(`LLAMA_TPROBE=2`). Gate those timers to decode-only iterations before using them for this work.

## The llama round today

`tools/server/server-context.cpp` + `common/speculative.cpp` (`common_speculative_impl_draft_mtp`), one sequence:

1. **Verify:** `llama_process(ctx_tgt)` with `[id_last, d1..dn]`, then `llama_synchronize` (host waits for logits).
2. **Sample + accept on the CPU:** the server samples every verify row (temp 0.8, top-k 20, top-p 0.95, min-p 0.05)
   and compares them with the drafts → `n_accepted`, the next token.
3. **`process()`:** a draft-context **catch-up decode** over the verify batch's rows. Each token is paired with the
   target's h row shifted by one (`dev_rows`: read in place on the device, the first from `pending_h`). Then a read
   of the last h row to the host (`pending_h`).
4. **`accept()`:** if fewer rows were accepted, another h-row read to the host.
5. **`draft()`:** step 1 decodes `id_last` + `pending_h`, then **per step**:
   - a `llama_process(ctx_dft)`, with prologue, launch and sync;
   - a CPU top-10 sample and the `p_min` test;
   - an h-row read;
   - the next step's batch.

So 2 + n draft-context decodes and 1 target decode per round, each a separate host-driven `llama_process` with its own
inputs, launch and sync, plus CPU sampling at every step and for every verify row.

## Strata's round (engine/include/strata/core/mtp.hpp, core/mtp.cpp)

- **One drafter "round graph"**: catch-up over the window's T cells, reading the verify window's final residuals
  *on the device*, then the draft chain from the last accepted row. Captured per T (1..max_t), so no per-round build.
- **Steps are captured graphs** fed by the previous step on the device. `mtp_select` does argmax and probability on the
  GPU, writes the next step's token and residual on the device, and writes draft j and its probability into **mapped
  pinned memory**. One event per step.
- **The host decides only the stopping:** it reads the mapped outputs as their events land and checks `min_p`
  (`chain_outputs_ready`). A window's size is often decided by its first outputs, so it doesn't wait for the whole
  chain. It can queue more steps behind running ones (`chain_more`).
- **Verify** is its own captured graph. Sampling is on the device, including temp > 0 ("coupled draft sampling" with
  the target's Philox draw).
- The drafter has its own **high-priority stream**, so the previous window's commit runs beside the draft.

## Design for llama, in phases

Each phase stands alone, is measurable (ms/round at `--spec-draft-p-min 0`, greedy-identical where applicable), and
removes a specific set of gaps.

### Phase A — device-side draft chain (removes ~1 gap per step)

Inside the draft context, keep the step loop's data on the GPU:
- argmax (or top-k 10) and probability as graph ops at the end of the draft graph;
- the next step's token id and h row written into the next step's input tensors on the device;
- token and probability into a small pinned/mapped output block, read by the host without a sync per step.

Doc 07 tried a version of this (`LLAMA_MTP_CHAIN`, TEMP) and saw no gain. Then, the draft was GPU-bound at ~1.1 ms
per step and the removed host waits overlapped with it. Re-measure against today's profile, which does show ~1 gap
≥ 200 µs per draft step. The difference may be the per-step prologue we have since cut. **Gate:** the step → copy gaps
disappear and draft wall time ≈ n × GPU step time.

Needs: `tok_embd` lookup on the GPU for the chained token. The fork has `LLAMA_MTP_GPU_EMBD=1` (+417 MiB, TEMP); or
read the row from pinned host memory in-graph (≈ the PLE question in doc 09). Also one graph slot per chained step, so
reuse holds.

### Phase B — fuse the catch-up with draft step 1 (removes 1 decode per round)

Make `process()` + the first `draft()` step a single draft-context graph: catch-up rows for the accepted window, with
the output taken at the last accepted row. Strata's "round graph". Requires knowing `n_accepted` before the draft
graph launches, which the host already does after step 2. **Gate:** one fewer `llama_process` per round; drafts
identical.

### Phase C — verify accept on the GPU (removes the post-verify gap)

Sample the verify rows and compare with the drafts on the device, writing `n_accepted`, the next token and the accepted
row index into the mapped block. Upstream `--backend-sampling` exists, but doc 07 found ROCm lacks ARGSORT for top-p,
and enabling it alone gave no gain. That was before A and B; on its own it doesn't remove a handoff, only shortens one.
- **greedy:** argmax per row on the GPU — simple, exact.
- **temp 0.8 with top-k/top-p/min-p:** needs a GPU sampler matching the CPU chain's semantics, and an RNG. The output
  distribution must stay correct (rejection sampling vs sample-and-match). **This is the riskiest part.** An option
  is a GPU top-k-first chain: top-k 20 makes top-p and min-p cheap on 20 candidates.

### Phase D — one host wait per round

With A–C on the device, chain verify → accept → catch-up/draft → (host reads the mapped block once) → next verify.
- The next verify's inputs (tokens, positions) can be written by the GPU, or uploaded by the host from the mapped block
  (one small async upload, now cheap).
- The host's remaining jobs: the stop decision, the server's bookkeeping (output text, KV/position counters), and the
  `before_compute` work (doc 09).

This is the structural endpoint, ≈ Strata's ~0.3 ms/round of host time.

## Where it lives

Mostly `common/speculative.cpp` (the MTP impl) and `llama-context` (the nextn rows, output blocks, the per-step graph
slots). Phase C touches the server's accept path (`common_sampler_sample_and_accept_n` and friends). Model files are
unaffected: the MTP graph only gains a sampling tail, built by the context, not the model. Like doc 09's work, it's
opt-in per env until each phase is proven.

## Risks / open questions

- **Phase A's earlier null result.** If draft steps are still GPU-bound, A is only worth it as groundwork for D.
  Measure the step gaps first.
- **Sampling semantics at temp > 0** (Phase C): exact equivalence with the CPU chain, RNG ownership, and probabilistic
  drafting (`result_q`), which wants the draft candidates on the host.
- **Server state** assumes the host knows each token as it's accepted: streaming output, stop strings, grammar. Grammar
  or other CPU samplers would have to disable the device round (fall back to today's loop).
- **Multi-slot** (`n_seq > 1`): the design above is single-sequence like the bench. Keep the old loop for parallel
  slots at first.

## Suggested order

1. Gate the spec-phase timers to decode iterations; re-profile one round's timeline (rocprof, kernel + API) to assign
   each ≥ 50 µs gap to a phase. ~half a day.
2. Phase A behind an env, measure.
3. Phase B.
4. Phase C greedy-only first (exact), then the temp > 0 sampler.
5. Phase D.

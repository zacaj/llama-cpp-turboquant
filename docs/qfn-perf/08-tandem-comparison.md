# 08 — tandem.cpp vs this fork

> **Status (hindsight, 2026-12-02): DONE, conclusions stand.** tandem.cpp measured slower here in
> both modes; ports 1–4 gave no gain and were not committed; **GDN_REPLAY was ported and landed**
> (−480 MiB VRAM, speed-neutral). Nothing to revisit. See [00-STATE](00-STATE.md) §3.

[tandem.cpp](https://github.com/IceAllManGoal/tandem.cpp) v0.5.0 (2026-11-23) is a patch set: 34 files, +12.3k / −0.6k lines, applied to llama.cpp
`f5222f25c` (2026-10-28). Like this fork, it targets Qwen3.8-Flash-Next with experts on the host, and it benchmarks against Strata.
This fork (`zac-stock`) is 749 commits newer upstream, plus TheTom's turboquant fork, plus 75 commits of its own.

Measured 2026-11-30 on the 7900 XT + 265K + 128 GiB, model `Swift-…-IQ3_XXS`, temp 0.8, no-thinking code/prose prompts,
600 tokens each, decode tok/s taken from the server log. tandem was built for gfx1100 with `GGML_HIP_GRAPHS=ON` and run with its
README flags (`-cmoe --moe-cache-mib auto -lm none -bs -ot token_embd=ROCm0`), plus `LLAMA_PLE_GPU=0` (see "Running it on ROCm").

## Results

| | code-nt | prose-nt |
|---|---|---|
| **no drafting**, this fork | **~41.6** (40.3–42.4) | **~43.6** (43.5–44.3) |
| no drafting, tandem | ~37.0 (36.0–37.6) | ~41.0 (40.4–42.0) |
| **MTP**, this fork (n-max 4, p-min 0.5, 65k d2t head Q2_0) | **~68–73** | ~48–55 |
| MTP, tandem (n-max 3, probabilistic, its 248k head Q4_K) | 42.4–59.1 (accept ~0.8) | 48.9–50.6 (accept ~0.46) |

This fork is ahead in every case: by ~5–12% without drafting, and clearly on code with MTP. Prose with MTP is about even. The
MTP rows don't use matching draft settings: each engine ran its own recommended setup.

Without drafting, profiled (rocprofv3, 150 tokens; tandem's numbers are inflated, see below):

| ms / token | this fork | tandem |
|---|---|---|
| whole token | 28.4 | 67.8 |
| kernels busy | 17.4 | 44.2, of which 27.2 is `k_host_add_wait` (the GPU waiting for the CPU's missed experts) |
| gaps < 10 µs / ≥ 10 µs | 8.0 / 2.5 | 8.5 / 14.3 |
| kernels / `hipStreamSynchronize` / H2D copies per token | 2206 / 40 / 40 | 2250 / 61 / 66 |

Under the profiler, tandem's CPU expert path slowed down far more than this fork's. Its CPU threads default to cores − 1,
unpinned, so they include the 265K's E-cores. This fork uses 12 threads pinned to 8–19. That is likely part of why tandem
loses without drafting too; it was not isolated.

## Running it on ROCm

- **Draft-model load hangs with defaults on.** `load_all_data` waits forever in `hipEventSynchronize`, and the cause is
  `LLAMA_PLE_GPU=1`. That default pins the 26.8 GiB per-layer embedding table so the GPU can read it from host memory. On
  ROCm 10.2 the pinning takes minutes: loads went from 4–7 min to 50 s with it off, and the draft model's load waits behind it.
  `LLAMA_MOE_ARENA_EARLY=0` didn't help. `LLAMA_MOE_NO_DEFAULTS=1` also loads, but untuned.
- **This fork's MTP heads don't load.** tandem expects a full-vocab head (`output.weight` 248320). The 65k d2t heads are this
  fork's loader feature (`05c01d8c5`). tandem trims the vocab at run time instead (`LLAMA_MTP_DRAFT_VOCAB=100000`).
- **Stock server responses carry no timings in the Anthropic API**, which this fork adds (`598c080e4`), so bench.py
  can't time tandem.
- tandem's own ROCm claim is "one RX 7900 XTX, less tuning" (ROCm 7.1). On that box it matched stock Strata
  (68.6 vs 69.7 tok/s, QFN IQ3_S + MTP, greedy).

## Feature map

Matches are from tandem's docs and code comments; the implementations were not compared line by line.

### Both have it (converged independently)

| idea | tandem | this fork |
|---|---|---|
| keep a graph per small batch shape (spec verify widths) | `LLAMA_GRAPH_POOL=6` | per-width graph slots `0b0dc26b9` |
| one CUDA/HIP graph per batch shape | `GGML_CUDA_GRAPH_KEY_SHAPE` | `9f3b3f52b` |
| BF16/float vector kernel up to 8 columns | `GGML_CUDA_MMVF_MAX=8` | `0ad948a88` (RDNA3 BF16 MMVF ≤ 8) |
| reuse quantized (q8_1) activations across matvecs | `GGML_CUDA_Q8_CACHE` | `b0d4d85c5`, `c70f86e5d`, `fed2483d1` |
| CPU computes part of the missed experts | `LLAMA_MOE_CPU=auto` (measured share), `k_host_add_wait` | doorbell CPU workers `6db4c5590`, pinned `e3879b32d` |
| QFN hyper-connection fusions | `LLAMA_HC_FUSE`, `GGML_CUDA_HC_MIX_FUSE` | `0ce996c28`, `24850ed94`, `2fa5c1f83` |
| gated delta net fusions | `LLAMA_GDN_DIRECT`, `LLAMA_GDN_GATES` | `e25a7bc81`, `77368c3bd` |
| conv state | `LLAMA_CONV_CONT`, `LLAMA_CONV_TAIL` | `25830c806` |
| token embeddings on the GPU | `-ot token_embd=ROCm0` (README) | `LLAMA_MTP_GPU_EMBD` (TEMP, chained draft only) |
| device-side MTP draft chaining | `LLAMA_MTP_CHAIN` (qwen4exp, off by default, undocumented) | `LLAMA_MTP_CHAIN` (TEMP, no gain: [07](07-spec-round-structure.md)) |

### Only tandem has it (candidates to port or measure)

- **Packed host-input uploads: `GGML_SCHED_BATCH_INPUTS=3`.** A graph's host inputs go up in one upload, which targets
  the per-input full sync found in [07](07-spec-round-structure.md). The related `GGML_SCHED_CALLBACK_SYNC` change
  (on by default) stops the host waiting on the split backend when a copy callback takes an input. **Highest-value
  candidate** for both the target submit (3.7 ms) and draft steps.
- **`GGML_HIP_STAGE_H2D`** (on by default): HIP-specific staging of host→device copies.
- **`GGML_CUDA_CPY_RUN`**: consecutive same-shape copies in one kernel.
- **`LLAMA_MOE_RB_PACK`**: routing results read back to the CPU in one copy.
- **`LLAMA_MTP_DEFER`**: MTP catch-up decode deferred to the next draft, which removes a decode from the critical path.
- **`LLAMA_GDN_REPLAY`**: one recurrent state plus the last step's inputs, replayed after a rollback, instead of a
  snapshot per draft position (450 → 135 MiB with 3 drafts). This saves VRAM for the expert cache.
- **`LLAMA_MTP_PMIN_FLOOR`**: p-min applies only once k drafts exist, so a round always verifies at least one draft,
  as Strata does.
- **`GGML_CUDA_SPIN`** (opt-in): spin in synchronize instead of sleeping, "as Strata does". This should cut the wake-up
  latency of the ~40 syncs per token. Cheap to test.
- **CPU expert kernels.** A custom Q2_0 × Q8_0 dot product (bit-plane activation layout), and multi-token IQ-quant
  kernels, each chosen by timing at startup. This fork's CPU misses use ggml's vec_dot. Relevant to IQ3_XXS misses.
- **Prompt processing:**
  - `LLAMA_MOE_UBATCH` (4096): larger batches.
  - `LLAMA_MOE_STREAM`: copy the next layer's experts while the current layer computes.
  - `LLAMA_MOE_OVERLAP`.

  Prefill was not measured here; this fork is ~3× behind Strata there (README).
- **RAM-limited operation:**
  - store mode: a pinned arena with O_DIRECT reads, SSD streaming, fault threads;
  - hot-expert save and load (`LLAMA_MOE_HOT_SAVE` / `LLAMA_MOE_HOT_LIST`);
  - VRAM borrowing for prompts (`LLAMA_MOE_FLEX`, CUDA VMM only).

  Not relevant with 128 GiB, except hot-list warm starts.
- **`LLAMA_PLE_GPU`**: the GPU reads the per-layer embedding rows from pinned host memory. Its ROCm pinning cost is
  above; untested whether it helps once loaded.
- ~86 undocumented, mostly off-by-default experiment flags (lookahead prefetch with the router computed on the host,
  shadow/fetch modes, MoE dedup, …).

### Only this fork has it

- **MoE cache lookup on the device** (`GGML_OP_MOE_CACHE_LOOKUP`, `4080b4a00`, `8e0e37105`): no host round trip per MoE
  layer for small ubatches. tandem plans on the host. This is likely the main reason this fork is ahead.
- Cache admission and swaps: CRF admit gain (`bbba1c7cf`); swapping hot CPU-computed experts in beside the next graph
  (`5c0495833`, `886dc355c`); the strided top-k read (`949d8b1af`).
- Shared expert ordered between the lookup and the merge, so the GPU works while the CPU computes the misses (`33eda4d5f`).
- MMVQ epilogue fusions:
  - GLU with mixed gate/up types;
  - matvec → act → mul;
  - shared-expert gate;
  - sigmoid gating;
  - `graph_optimize` moves a leaf view so the cached experts' GLU fuses.
- Sparse vector flash attention, for 1 and ≤ 16 queries (`456940b27`, `ff7bddfa1`).
- mmvf tuned for RDNA: one warp per row for many short rows; 1024-thread blocks for a few long rows.
- MTP draft heads with a reduced vocab (d2t 65k) and other converters' exports (`05c01d8c5`). The 65k Q2_0 head is
  1.4 GiB in VRAM vs tandem's ~1.8.
- Hadamard-folded experts and TQ2_T/TQP weight types (Gyro-M), and the turbo4/Q6_0 KV types.
- Server timings in Anthropic responses, request logging, KLD/PPL tooling.

## Takeaways

1. tandem isn't a replacement on this machine. It's slower here in both modes and needs a workaround to run MTP on ROCm.
2. The two forks converged on the same list (graph per shape, q8 reuse, HC/GDN fusions, CPU-computed misses). The
   differences are in the expert path: device lookup here, a host-planned share plus tuned CPU kernels in tandem.
3. Worth porting or measuring here, in order of expected value for this fork's MTP round ([07](07-spec-round-structure.md)):
   1. `GGML_SCHED_BATCH_INPUTS` and the callback-sync change;
   2. `GGML_CUDA_SPIN`;
   3. `LLAMA_MTP_DEFER`;
   4. `LLAMA_MTP_PMIN_FLOOR`;
   5. `GGML_HIP_STAGE_H2D`;
   6. `LLAMA_GDN_REPLAY` (VRAM back for the cache);
   7. the CPU IQ/Q2_0 kernels;
   8. the prefill streaming, if prompt speed matters.

## Ports 1–4 tested (2026-12-01)

Items 1–4 from the takeaways above were ported onto `0b0dc26b9` (branch `tandem-ports` in `~/bin/llama.cpp-wt`, uncommitted)
and measured. **None gives a measurable speedup on this machine, so none was committed.** The code is kept as patches in
[tandem-ports/](tandem-ports/) (base `0b0dc26b9`), with the bench scripts in [tandem-ports/bench/](tandem-ports/bench/).

| port | env | ms / verify round vs base | output |
|---|---|---|---|
| packed host-input upload | `GGML_SCHED_BATCH_INPUTS=3` | same (51.4 vs 50.6 code, 46.3 vs 46.9 prose, medians) | identical to base |
| unpacked async inputs + event | `GGML_SCHED_BATCH_INPUTS=2` | not measured at fixed width | identical to base (6-request sequence, 2 servers) |
| spin in synchronize | `GGML_CUDA_SPIN=1` | same (within base's range on every request) | – |
| deferred MTP catch-up | `LLAMA_MTP_DEFER=1` | same (±0.5 ms) | differs from base (different draft history), stable across runs |
| batch inputs 3 + defer + spin | | ~1 ms lower on code, ~0.5 on prose; not reproduced by any part alone | – |
| p-min floor | `LLAMA_MTP_PMIN_FLOOR=1` | not measured at fixed width (changes the width by design) | – |

The `GGML_SCHED_CALLBACK_SYNC` no-wait change is in the batch-inputs patch, on by default there.

### How to measure this kind of change

- **tok/s with MTP at temp 0.8 can't resolve a few-% change.** Draft acceptance swings 0.42–0.50 between identical runs,
  which moves prose tok/s by ±8%.
- **Use ms per verify round at a fixed verify width.** Run with `--spec-draft-p-min 0`, so every round drafts n-max, and
  compute `eval_ms × mean_len / n_tokens` per request from the server log ([msround.py](tandem-ports/bench/msround.py)).
  Requests at the same position then agree within ~1 ms across servers. A round is ~49–54 ms for code and ~45–48 ms for
  prose at n-max 4. Compare position by position, because the first request after warm-up is consistently slower.
- **Greedy output depends on request history.** On a fresh server, the same temp-0 prompt gives a different output for
  the first ~3 requests, then settles. The sequence repeats exactly on every server. This is likely because the expert
  cache warms up: a miss is computed by the CPU (`vec_dot`) and a hit by the GPU, and they round differently. So to
  compare outputs, compare a fixed request sequence from a fresh server, not a single request.

### Notes on the ports

- **Defer needs copied rows.** The first port read the stashed target rows in place in `h_nextn_dev`. The server skips
  `draft()` when it reuses a partial draft, the next target decode then overwrites those rows, and the stash had to be
  dropped. The working version adds `llama_copy_embeddings_nextn_rows()` (a device copy on the target's stream into
  `LLAMA_NEXTN_STASH_ROWS` spare rows per sequence). `process()` decodes a leftover stash, but only when it directly
  precedes that sequence's tokens: a new request starts over at pos 0, and decoding the old stash there fails.
- **Mode 2 is not racy here.** Mode 2 also queues CPU-split outputs (compute buffer) without waiting. Limiting it to
  `GGML_TENSOR_FLAG_INPUT` tensors changed nothing.
- **Why nothing moved.** These ports each remove one or two host↔device handoffs (~0.1–0.5 ms). The ~10 ms of host time
  per round ([07](07-spec-round-structure.md)) is spread over many handoffs. Closing it needs the device-resident round,
  not trims.

## GDN_REPLAY ported (2026-12-01, `87b1554c7`, `de8397853`, on `zac-stock`)

Item 6 of the takeaways. With MTP rollback (`n_rs_seq` 4), every gated delta net layer kept 5 snapshot planes of its
recurrent state S, one per rollback depth. `LLAMA_GDN_REPLAY` keeps:
- one S plane: the state before the last ubatch of ≤ K = 5 tokens;
- that ubatch's op inputs per token (k, v, g, β).

After a rollback of r tokens, the next ubatch first replays the K − r kept tokens. On by default in `models.yaml`'s
native backend env.

- **Memory:** RS buffer 562.85 → 143.38 MiB. S drops from 540 to 108 MiB, the kept inputs take 12.5 MiB, and VRAM in
  use is 477 MiB lower.
- **Output:** greedy is identical to the snapshot path (6 × 300 tokens, several servers, worktree and main builds). The
  replay runs the main loop's own per-token update, so a replayed state is the same bits the snapshot held.
- **Limits:** qwen4exp only, `--parallel 1` (one cell), every recurrent layer on the GPU. Otherwise it switches itself
  off. The R (conv) state keeps its snapshot planes (21 MiB).

Two versions; the fused one is what `=1` runs:

| `LLAMA_GDN_REPLAY` | how | ms / round vs snapshots, same cache |
|---|---|---|
| `2`: graph | `get_rows` of the kept inputs, the plain op on K tokens (slots past the kept ones read an always-zero row: β = 0, g = 0 leave S exactly as it is, so the graph shape is fixed), the plain op for the ubatch, `set_rows` to keep its inputs | **+1–1.5 ms** (~9 small kernels per GDN layer, 48 layers) |
| `1`: fused | `ggml_gated_delta_net_replay`: one launch loads the S row, replays, stores the state, and writes the inputs while running the ubatch. Prompt ubatches: a replay-only launch, then the chunked kernel, or the recurrent kernel if the chunked one declines | **±0** |

Spending the freed VRAM on the expert cache (11000 → 11400 MiB) raised hits from 84.4 to 85.6% but gave only ~0–0.5 ms
per round (fixed width, 2 rounds). That's ~1%, less than the 1.5–2 ms a plain 11000 → 11400 run had suggested. So
`qfn-strata` stays at 11000 and the 480 MiB is display headroom. That matters on this card: at ~300 MiB free the
desktop once failed to pin framebuffers and the PC hard-froze.

### Expert cache size vs speed (fixed width, without replay)

| cache MiB | hit rate | code ms / round | prose ms / round | note |
|---|---|---|---|---|
| 10600 | 82.7–84.1% | ~52–54 | ~46 | |
| 11000 | 84.2–84.5% | ~48–51 | ~45 | current |
| 11400 | 85.5–85.6% | ~47–48 | ~44.5 | ~400 MiB free, the margin that froze the desktop |
| 11800 | 86.4% | 51.5, 58.8 | ~44 | 20450 / 20464 MiB used; slower (memory pressure) |
| 12200 | – | – | – | failed after starting |
| 12600 | – | – | – | out of memory at load |

### Measurement notes added here

- **The first server after a rebuild or reboot can diverge.** It produced a different greedy sequence twice, on two
  builds. Later servers on the same build all agreed. Treat it as warm-up.
- The TEMP probes in the main tree (see [07](07-spec-round-structure.md)) change greedy output, through the mmvq table
  edit. Compare greedy only within one build.

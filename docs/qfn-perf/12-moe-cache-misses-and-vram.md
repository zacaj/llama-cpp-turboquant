# 12 — The MTP gap is expert-cache misses on the CPU, and VRAM is the lever

Status: **measured** (measurements 2026-12-06, written 2026-12-07). Supersedes the MTP-gap conclusions of
[07](07-spec-round-structure.md) and [11](11-kernel-dispatch.md) for the **current** configuration. Summarised in
[00-STATE](00-STATE.md) — **that file wins if this one disagrees.**

Configuration throughout: `args-mtp68k` (qfn-strata MTP, `-ub 4096`), 150-token decode window (`decode_window.py`),
MTP draft accepted 71–76 of ~140 per window.

---

## The finding

The ≥200 µs GPU stalls in llama's MTP decode are **the GPU waiting on MoE expert rows that the CPU computes**
(cache misses, a "doorbell" per layer), not handoffs in the speculative loop. Found by sampling the CPU with `perf`:
the main thread spends ~87% of its time spin-waiting on GPU signals, and the 12 MoE CPU workers are busy throughout.

| CPU-miss doorbells, one window (cache 10340, borrow 2048) | |
|---|---|
| doorbells with misses | 4,678, computing 21,031 expert rows |
| CPU time per doorbell | quantize 8.7 µs, gate/up **143.6**, act 3.3, down **73.6** → **~229 µs** |
| steady-state GPU gaps ≥200 µs | ~4–5 per round, each ~230–310 µs, matching the doorbell cost |

A layer with ≥1 miss costs its doorbell's CPU time on the critical path, because a decode-width layer's GPU work
is too short to cover it. So the cost scales with **how many layers miss per round**, not with the miss count.

Earlier readings of the same stalls as "host handoffs at phase boundaries" (doc 10's Phase A–D plan) were wrong about
where the time goes. The Phase A device-draft-chain re-test below confirms it.

## Hit rate is the lever: llama vs Strata

Both report the same unit: routed (token, expert) entries during decode, hit = resident in the VRAM cache.

| engine | cache | context | free VRAM | window hit rate |
|---|---|---|---|---|
| llama, `--moe-borrow-ub 2048` (start of day) | 10,340 MiB | 72K | ~500 MiB | 90.5% |
| llama, `--moe-borrow-ub 512` | 10,680 MiB | 72K | ~536 MiB | 92.0% |
| llama, `--moe-borrow-ub 512` (**current prod**) | 10,960 MiB | 72K | ~509 MiB | **92.25%** |
| Strata, `strata-mtp-prof.json` | 12.15 GiB (7,520 experts) | 256K | 842 MiB | 94.5% |

Hit rate gains flatten: the first +340 MiB of cache bought +1.5 points, the next +280 MiB +0.3. Strata's remaining
two points come from ~1.45 GiB more cache than llama has, which llama gets by shrinking non-expert VRAM (below).

llama's VRAM after load, cache 10,340 (from `common_memory_breakdown_print`, before today's changes):

| item | MiB |
|---|---|
| dense model weights (ROCm0) | 3,785 |
| KV (72K, q8) + recurrent state | 899 + 225 + 125 |
| compute, normal slot (ubatches ≤ borrow threshold) | 1,275 (at borrow 2048) |
| MTP draft model + context | ~883 |
| MoE cache | 10,335 |

## What changed today

| step | commit | effect |
|---|---|---|
| `--moe-borrow-ub 2048` → `512` | config (`cbdd93c94`) | ubatches of 513–2048 tokens borrow too; normal-slot buffer 1,275 → 995 MiB; cold prefill 794–842 t/s (vs 750–822); late-edit reuse unchanged at 83.3% |
| QSA re-pool bound (`cbae922f9`) | llama.cpp | the k-pool re-pool list is reserved for what a ubatch of its size can touch (`n_tokens/kpool + n_seqs`), not every block in the cache. A regroup needing more runs in the big slot (`needs_full_reserve`). Measured: VRAM after load 19,838 → 19,558 MiB (−280). See note below |
| cache 10,680 → 10,960 | config (`cbdd93c94`) | +280 MiB of cache using the freed VRAM; hit 92.0 → 92.25%; t/s within noise |
| borrow-8 crash fix (`734bd1541`) | llama.cpp | see "Crash" below |

Window t/s, 3 alternating runs per arm (noise is ±3 t/s on this box, so these are rough):

| arm | runs | mean |
|---|---|---|
| borrow 2048, cache 10,340 (start) | 63.9 / 65.3 / 65.3 | 64.8 |
| borrow 512, cache 10,680 | 69.4 / 69.3 / 68.9 | 69.2 |
| borrow 512, cache 10,960 | 69.9 / 69.3 / 67.3 | 68.8 |

A single window on the stripped build at 10,960 gave 64.1 t/s, so the true step is somewhere around +4–6%, not the
+7% the first arm suggests. Multi-turn (2.3K prompt then six short follow-ups) gave short-turn prefill ~60 t/s and
decode 66–82 t/s per turn.

**Note on `cbae922f9`:** its message says "~280 MiB less VRAM after load" from the width-slot buffers. The after-load
VRAM drop is measured; the log line for the normal-slot buffer still reads 994.94 MiB after the change, so which buffer
shrank is not confirmed.

## The slot-0 buffer: what is in it

The normal-slot compute buffer (995 MiB at borrow 512, 948 at 256, 925 at 128) is the largest non-expert item left.
Reading the reserve graphs:

- **The 1-token decode graph** (sizes the width slots): sum of all non-view nodes 417 MiB. The biggest are 12 full-context
  key gathers, `[128 × 72192]` f32, 35 MiB each, one per sparse-attention layer, plus 12 over the compressed keys
  (8.8 MiB each). The re-pool bound removed the full-context ones from the width slots.
- **The 128-token graph:** sum 7,452 MiB across ~4,000 nodes, ~155 MiB per layer of working set (MoE down/weighted
  588 MiB each in total, `hc_gate` 475, `hc_combine` / `l_last` 235 each, indexer masks 212).
- **Allocator log at borrow 128:** the high-water mark climbs on device copies of host-weight expert tensors
  (`ffn_down_exps` 450 MiB per layer, appearing in the reserve graph). This is the expert-copy floor of ~925 MiB.

So the buffer is larger than its live tensors because the reserve plans for device copies of expert weights in a
mid-size graph. Shrinking it means either not reserving those copies (the mid-size ubatch path, below) or changing
how the scheduler places host-weight MoE in split graphs. Neither is done.

Borrow threshold vs VRAM (load, cache 10,960 unless noted):

| `--moe-borrow-ub` | slot-0 buffer | VRAM after load |
|---|---|---|
| 512 | 995 MiB | 19,840 |
| 256 | 948 MiB | 19,841 |
| 128 | 925 MiB | 19,786 |
| 8 | (not printed) | 18,875 |

Borrow 8 frees ~965 MiB, and it is the only setting that does (the mid-size range is what the expert copies cost).

## Borrow 8: a crash, then neutral

With `--moe-borrow-ub 8`, the big slot also runs short follow-ups (9–32-token ubatches) and used the MoE slot maps for
the **borrowed** groups, whose memory is the compute buffer. The GPU faulted (`Memory access fault by GPU ... Page not
present`) on the first follow-up after a 2.3K prefill, in both runs. Borrow ≥32 never sent such ubatches to the big
slot, so it was latent.

Fix, `734bd1541`: `layer_borrowed(il)` makes the device lookup, slot map and CPU map return nullptr for layers of
borrowed groups while borrowing is active, so those layers take the host-weight path, as large ubatches do.
Verified: fresh short prompt and 2K-then-23-token turns, 0 faults; bench config unchanged at 92.25%.

Multi-turn, fixed build, 2 runs each (`tu-*`; italic outliers ~40 t/s appear in both arms):

| | borrow 512 (cache 10,960) | borrow 8 (cache 11,880) |
|---|---|---|
| hit rate, turns 0–5 | 73–84% | 74–85% (+~0.5 pts) |
| decode t/s, mean of turns | ~69 | ~67 |
| short-turn prefill | ~60 t/s | ~52 t/s |
| VRAM peak | 19,962 | 19,882 |

Borrow 8 has the hit rate but not the speed: each turn wipes 11 layers' groups, which then refill, and short-turn prefill
runs uncached. **Keep borrow 512.** Borrow 8 becomes worth revisiting only if mid-size ubatches (9–512 tokens) can use
the cache without the scheduler reserving full device copies of expert tensors (the ~925 MiB floor above).

## Phase A re-test (device-side draft chain): null again

Stash `8f792a3e8` applied on a worktree at `ed67ae986` (worktree since removed, branch deleted). Cache 9,920 for both
arms, since `LLAMA_MTP_GPU_EMBD=1` costs +417 MiB.

| arm | t/s, 2 runs | gaps ≥200 µs per window | 50–200 µs | <10 µs |
|---|---|---|---|---|
| chain off | 55.15 / 54.98 | ~350 gaps, ~150 ms | 120 ms | 750 ms |
| chain on (`LLAMA_MTP_CHAIN=1 LLAMA_GRAPH_SLOTS_MTP=1 LLAMA_MTP_GPU_EMBD=1`) | 52.70 / 52.68 | ~350 gaps, ~140 ms | 87 ms | 803 ms |

Greedy output is identical for code and prose. The chain runs all four draft steps where the host would stop at `p_min`,
adding ~14K small dispatches, so it nets about −4%. The large gaps did not move, which is the evidence that they are not
in the draft steps. Branch and worktree removed; the stash remains.

## Crash-safety notes and other traces

- **Single 13.5-second host-to-device copy** in one llama profile (`prof-llama-h2h`, 9.2 t/s). Kernels and small gaps were
  normal, so the stall was one copy. It did not recur in the repeat (`prof-llama-h2h2`, 55.8 t/s). Treat as a machine
  hiccup unless it returns; if it does, it is a production problem.
- **Strata profile runs** need `STRATA_PROF_OUT` set (the wrapper reads it), and the engine process is `strata-host`, not
  `strata`. A stale Strata server ignored SIGINT and kept port 3019; `prof-strata.sh` now sends SIGTERM to leftovers.

## Head-to-head, same 150-token window, prod configs (2026-12-06)

| per round | llama | Strata |
|---|---|---|
| wall, profiled | 38.2 ms (55.8 t/s) | 28.5 ms (68.8 t/s) |
| kernel compute | 22.6 ms | 18.8 ms (+1.1 ms in `wait_flag_ge` spin) |
| dispatches | 2,872 | 2,145 |
| gaps < 50 µs | 10.6 ms | 7.9 ms |
| stalls ≥ 50 µs | 3.6 ms | 0.6 ms |

Largest llama kernel items per round: `mul_mat_vec_q` 5.4 ms (333 dispatches), `mul_mat_vec_q_moe` 4.5 ms (76),
`mul_mat_vec_f` bf16 ~4.2 ms (492), `mul_mat_q_few_wmma` 1.9 ms (51), `moe_cache_merge` 1.0 ms (48),
`moe_cache_resolve` 0.46 ms (48). The small-kernel tax: `quantize_q8_1` ×272, `k_get_rows_float` ×152, `k_bin_bcast`
×136, each 1–2 µs of work and ~3 µs of dispatch cost each.

Strata's MoE runs as a fused gate+up (`native_gu_fused`) and a down kernel, with a separate doorbell publish. Llama runs
quantize, gate/up, down, and cache `resolve` / `merge` passes. `merge` is overhead from the CPU-miss design.

## VRAM breakdown vs Strata (2026-12-11, Swift-Qwen3.8-Flash IQ3_XXS, 7900 XT 20,464 MiB, 16K ctx, no spec)

Strata's `GET /metrics` `engine.vram_*_mib` against llama's load log (`-ub 4096 --moe-borrow-ub 31 --moe-cache-mib -700`, `-ctk/-ctv q8_0`; Strata `--kv int8 --kv-resident 16384`). MiB:

| | llama | Strata |
|---|---|---|
| dense weights | 3,784 | 3,460 (weights) |
| KV + recurrent state | 368 (204 + 51 KV, 112.6 RS) | 778 (`kv`) |
| compute / activations | 41 (slot 0, after the fix below); 1,630 for the borrowed big slot | 102 (`act`) |
| expert cache | 12,692 now; ~14.3k with the freed slot-0 buffer; ~14.8k with half the internal margin | 15,022 pool, 9,055 slots |
| free at idle | 2,492 now; ~900 after the cache takes the freed buffer | ~436 |
| other programs (desktop) | 255 | 433 |

**With the MTP / draft config (2026-12-12, 16K ctx, `LLAMA_QWEN4EXP_NO_PLE=1`, `--moe-cache-mib -700`, 512 MiB internal reserve, `--spec-draft-n-ubatch 256`).** Strata runs `strata-swift-iq3_xxs.json` (drafting reported as `dflash2`, `spec` 8, `mtp_max` 6; its `/metrics`), llama the `draft-mtp` sidecar with Q2_0 experts. MiB:

| | llama (draft) | Strata (draft) |
|---|---|---|
| dense weights | 3,722 | 3,460 |
| KV + recurrent state | 391 (204 + 51 KV, 125.5 RS, draft KV 8.5 + 2.1) | 778 (`kv`, a wider bucket, see below) |
| draft weights | 872.8 | 822 (`drafter`) |
| compute / activations | 137 (slot 0 40.8 + the draft's 96.2); 1,630 borrowed for big ubatches | **2,046** (`act`; 102 in the no-spec config) |
| **expert cache** | **13,375** | **12,304** (7,435 slots) |
| free at idle | 599 (idle used 19,865) | 810 (`gpu_mem_used` 20,027, including ~450 of other programs) |

- The Strata column above is `strata-swift-iq3_xxs.json`, which drafts with `dflash2`. With **`drafting: mtp`**
  (`strata-swift-iq3_xxs-mtp.json`, the like-for-like drafter): weights 3,460, kv 778, **drafter 842**, **pool 12,446 (7,520 slots, cache
  12,441 MiB)**, act 1,860, free 840, own 19,607, `gpu_mem_used` 20,086. So the cache comparison with the like-for-like drafter is
  **13,375 vs 12,441 MiB: ours 7.5% (934 MiB) larger**.
- With the draft the cache is **8.7% larger than Strata's** (13.4 vs 12.3 GiB), not smaller: Strata spends ~2 GiB on `act` in this config (prompt buffers; 102 MiB without a draft).
- Without `--spec-draft-n-ubatch 256` the draft's compute buffer is **1,525 MiB** and the cache falls to 11,948 MiB. The `mtp` trait in `models.yaml` sets it; a hand-built command line will not.
- The idle figure is without a long prompt. The draft context and the pool grow on the first requests (a 64-token request added 14 MiB here); a 25K prefill has not been checked with the draft.

**How to read Strata's figures.** Each part is the *drop in free VRAM* (`cudaMemGetInfo`) between phase markers, not a tensor size (`vram_phase` in `engine/src/program/generate.cpp`). Its `kv` bucket is everything allocated after the weights until the KV session is up: the session buffer (KV window and recurrent state), PLE scratch, `d_parts`, mrope tables and the layer-split arena. So it is not comparable to llama's KV buffers. Our device pool (expert copies and workspaces, ~400 MiB at `-ub 4096`, allocated on the first requests) belongs against it: 368 + ~400 is ~770 MiB vs 778 (the pool figure is from memory, not measured here). The earlier "KV -410 MiB for us" and "runtime +530 MiB for us" lines were the same bucket counted two ways and roughly cancel.

**What is left of the gap to Strata's 15.0 GiB cache:** the internal margin (we leave 1,724 MiB at sizing and ~840 MiB goes to the pool and runtime after it; Strata leaves ~436 MiB free), the slot-0 buffer (below) and the dense weights (+324 MiB, unexplained).

**The slot-0 buffer, found and fixed.** With `--moe-borrow-ub`, slot 0 should be sized for `min(n_ubatch, borrow_ub)` tokens, but the log still said 1630 MiB for it at borrow 16 and idle VRAM was the same as at borrow 512. The auto-fill reserves once before the cache exists (a 4096-token graph), and the re-reserve reused that scheduler (`sched_new` -> `can_reuse`), which never shrinks. `moe_cache_init` now drops the scheduler when borrowing is enabled. Result at 16K: slot 0 1630 -> 7.7 MiB (borrow 16) / 40.8 MiB (borrow 31); idle free VRAM 888 -> ~2,500 MiB; prefill unchanged on `code-25k` (870-875 t/s at borrow 31 and 512, vs 870-875 before); decode and hit rate within noise. Borrow 31 sits just under `GGML_OP_OFFLOAD_MIN_BATCH` (32), so every graph that offloads host-weight ops (the ~450 MiB floor above) runs in the borrowed slot, for 33 MiB more than borrow 16. **The cache did not grow at that point**; the follow-up (item 1 below) sizes it from the borrow-aware reserve.

Do not raise `GGML_OP_OFFLOAD_MIN_BATCH` globally to shrink that floor: `code-25k` prefill fell from 873 to ~110 t/s (the offloaded ops are the host-weight expert matmuls).

## Open

**To do from this section, in order:**
1. ~~Size the cache after the borrow-aware reserve~~ **Done 2026-12-11** (`66d7bf1e7`, `5f07aa4e1`). Slot 0 is reserved for `min(n_ubatch, borrow_ub)` tokens before the cache is sized (`borrow_probe`), the auto-fill always runs after the target warm-up and the draft, and its scheduler is dropped before measuring and again after the cache exists (the warm-up had grown it, and a reserve never shrinks a buffer). The margin is `--fit-target` (system) + `--internal-reserve-mib` / `LLAMA_ARG_INTERNAL_RESERVE_MIB` (llama's own, default 256) per GPU. Result at 16K ctx, borrow 31, 512 MiB internal: cache 12,722 -> 14,308 MiB, idle free 834 MiB (Strata ~436), slot 0 40.8 MiB. At 32K ctx the cache is 14,015 MiB (borrow 31) vs 13,109 (borrow 512, whose slot 0 stays ~575 MiB: prefer 31). `code-25k`, same binary, borrow 31, auto 14,015 vs fixed 12,428 MiB, 3 runs each: prefill 876 vs 870 t/s (run spread +-15; sweep 10's 807-841 was noise), decode 44.6 vs 44.5 t/s (spread 43-47), hit rate 87.8% vs 83.3% (spread 81-91%). So the cache is Strata's size and costs nothing, but the speed gain is not visible at this noise level; the remaining gap to Strata is not cache size. **Still open:** how tight ~390-830 MiB idle free is with an MTP draft and after a 25K prefill (the Heretic case that set the old 1 GiB margin), and the MTP-config hit rate and t/s with the larger cache. `GGML_CUDA_POOL_LOG=1` (after boot) shows what the pool grows by.
2. **The dense-weight discrepancy:** ours 3,784 MiB vs Strata's 3,460 (+324). Not looked into. Candidates: which tensors are on the GPU (`-ot per_layer_token_embd=CPU` on ours vs Strata's `--ple-io direct`), the output/embedding quantization, and anything we keep resident that Strata streams.
3. **KV streaming** is item 4 in the ranked list below and in `00-STATE` section 4. With Strata's numbers it has little to gain at 16K: the real KV difference is small once the buckets are compared, so streaming matters for long context, not for this gap. Design status: `docs/kv-streaming.md` — phase 1 landed (pool + unpinned mirror, context capped); phase 2 as sketched would read the whole prefix per step, which is wrong for indexer models. The reference designs are Strata's residency-map/resolve and stew675's window+attendance-pool, neither of which is a Phase 2 completion.
4. ~~Make the internal margin an option~~ Done: `--internal-reserve-mib` / `LLAMA_ARG_INTERNAL_RESERVE_MIB` (default 256 MiB); the log line splits it into user / system / internal.
5. **TODO: the Q6_K `linear_attn_qkvz` matmul takes the cuBLAS path for every prefill ubatch above 128 tokens on RDNA3.** `ggml_cuda_should_use_mmq` (`ggml/src/ggml-cuda/mmq.cu`, ~line 520) allows MMQ for Q6_K only up to `ne11 <= 128` on RDNA3_0. Above that, the call dequantizes the 2048×12288 weight to f16 (48 MiB, in the pool on every call), converts the input (2 KiB per token) and the output (24 KiB per token) to f16. Found 2026-12-11 from the pool attribution logs (`pool#0`, `op MUL_MAT 'linear_attn_qkvz-N'`). Two things to check: (a) benchmark MMQ for this layer at 512–4096 tokens (the threshold was set for TOPS reasons; a forced-MMQ build would show whether it is slower there); (b) tag the three cuBLAS pool allocations by role so the log names them, then rerun the `-ub` sweep to see how much of the pool floor and the stranded-cache overrun comes from them. Also check the weight types of the other Q6_K tensors, since they would hit the same path.

**Fixed 2026-12-11: the `--moe-cache-mib -N` auto-fill under-reserved VRAM.** Three allocations came after the cache was sized. (1) The second `sched_reserve()` rebuilt the scheduler, because `graph_max_nodes` only counted the MoE term once the cache existed; now the auto-fill counts it too, so the scheduler is reused. (2) The draft model and its context: with a draft, the server now calls `llama_moe_cache_autofill` (`moe_cache_defer`) after the draft exists. (3) The device pool, which grows on the first requests: the internal margin is 1024 MiB, not 256. Heretic Q5_K_M, `-1`, `-ub 2048`, MTP sidecar: cache 12190 MiB (was OOM), 6.8K-token prefill 1292 t/s, decode 50–58 t/s, ~0.5 GiB free after requests. At 256 MiB the pool flushed on every allocation and decode fell to 12 t/s. Cost: every `-1` cache is 768 MiB smaller than before (not re-measured on qfn-strata).

Original analysis (the pre-fix state, for reference): the auto-fill in `src/llama-context.cpp` sized the cache from the free VRAM after the first `sched_reserve()`, then re-reserved. It left out two costs:
- The re-reserve allocates a second compute buffer unless `--moe-borrow-ub` is set. Heretic Q5_K_M at `-1` with `-ub 2048` (uncommitted `models.yaml` rule, no borrow): cache 14231 MiB, the re-reserve needed 1734 MiB, OOM at warmup.
- The MTP draft loads after the cache and is not counted. Same model at `-2048` (cache 12184 MiB): main model and compute loaded, then the draft failed with 1835 MiB free against a 1237.8 MiB allocation.
- `-4096` (cache 10136 MiB) loads with the draft: 61.06 tok/s, hit rate 0.635. `-N` is VRAM left free, so a larger N gives a smaller cache.

The fit pass aborts when `-ngl` is set, so nothing corrects this. Options: subtract the second compute buffer when not borrowing, and reserve the draft's file size; or load the draft before sizing the cache. With the fix, the Heretic profile runs at `-1`. `-4096` (cache 8863 MiB, 48 t/s on a short request) remains the fallback if the pool needs more room.

Ranked by estimated value, none started:

1. **Dispatch count, MoE block.** Fusing quantize into the matvec, gate+up into one kernel, and merge into down. Worth
   kernel time and dispatches together; scope it on one layer at widths 1 and ~3 before building.
2. **Mid-size ubatches on the cache path** (9–512 tokens without full expert copies in the reserve). The only route to
   borrow 8's ~965 MiB, and to Strata's hit rate.
3. **Small-kernel fusion** (`quantize_q8_1`, `get_rows`, `bin_bcast`): ~2.5 ms/round of dispatch cost, simpler than 1.
4. **Streamed KV** (a resident window, the rest in host memory). Needed anyway for long contexts, and it frees VRAM as a
   side effect. The KV is all on the GPU today: at 72,192 cells (q8_0, 12 full-attention layers) the main KV is 899 MiB
   and the MTP draft's 225 MiB, ~1.1 GiB. A 16k window would cost ~255 MiB, freeing ~870 MiB for the cache. By this
   doc's own numbers that is a small speed gain: +280 MiB of cache gave 92.0 -> 92.25% hit rate, within noise on t/s, so
   +870 MiB is perhaps +0.8 pt. Do it for context length, not for t/s. Avalon lends the unused KV tail to its cache
   instead (`moe_cache_kv_range` / `moe_cache_attach_kv` in its `moe-cache.cu`); that only works while the context is
   short, and streaming makes it unnecessary.
5. **The slot-0 compute buffer** (995 MiB at borrow 512, resident during decode). It is not new: see "The slot-0
   buffer" above. The 1-token decode graph's live tensors sum to 417 MiB, the rest is the reserve planning device copies
   of expert weights for mid-size graphs (~925 MiB floor). Borrow 8 recovered ~965 MiB and gained ~0.5 pt hit rate but
   no speed (it wipes 11 layers' groups each turn), so the expected value is low until item 2 exists.

Avalon (freriadoc/Avalon, a buun-lineage fork, claims 98 t/s with MTP on a 7900 XT) lends compute buffers, the KV
tail and the prefill prefetch zones to its cache. Our `--moe-borrow-ub` is the compute-buffer half of that. Its
tail skip (a lossy approximation, off by default in Strata) is not used here, so the comparison stays like for like.

Tabled from earlier: late-edit checkpoint spacing with ub 4096 (reuse 83.3%, Strata's late-edit numbers unmeasured).
Unlocated: MTP greedy output differs with and without warm-up (verification exact).

## Reproduce

Scripts live in `~/tmp/llama-ab/` (outside the repo):

- `window-llama.sh TAG ARGSFILE`: one unprofiled window, prints `WINDOW` and the request's `MOE` cache stats.
- `prof-llama.sh TAG ARGSFILE`: rocprofv3 over the window. `prof-strata.sh TAG CFG`: the same for Strata.
- `perf-llama.sh TAG ARGSFILE`: `perf record` of llama-server (CPU), needs the `sonic-f44` toolbox. See the trap below.
- `vramgrow.sh TAG UB CACHE [args]`: VRAM after load, after a 25K cold prefill, and after decode.
- `crash.sh`, `turns.sh`: the borrow-8 repro and the multi-turn run.
- `regroup.sh`: edited-request correctness, old build vs new (byte-identical on `cbae922f9`).

`decode_window.py` (in `tools/`) now also prints the request's MoE cache stats as a `MOE` line.

# KV streaming: phase 1 status, the phase 2 risk, and the reference designs

Design note for the `--kv-stream` / `--kv-resident-mib` work (`c652e0e11`).
Written 2026-12-14 after reviewing the Phase 1 code and the three reference
implementations (achyudh fork, stew675 fork, Strata). The goal that matters:
200k+ context with the KV budget freed for the MoE cache, with no material cost
at small context lengths.

## What is landed (Phase 1)

- CLI: `--kv-stream`, `--kv-resident-mib` (`common/arg.cpp`, `common/common.h`).
- `src/llama-model.cpp` (~line 3463): `create_memory()` computes `pool_cells`
  from the budget and **shrinks the KV tensor to pool_cells**. Context is capped
  at pool cells; no streaming above the pool.
- `src/llama-kv-stream.{h,cpp}`: allocates a plain (unpinned) malloc host
  mirror sized to pool_cells, and provides `writeback_from_gpu()`
  (VRAM -> host, after graph compute).
- `llama_kv_cache::set_kv_stream()` (`src/llama-kv-cache.cpp` ~line 68).

## Issues with the phase 2 plan as sketched

Phase 2 as documented in `src/llama-kv-stream.h` ("when context exceeds
pool_cells, evicted pages live in the host mirror; before attention, a gather
buffer in VRAM is filled from pool + host") has three problems:

1. **It reads the whole prefix per step, not the attended subset.** The
   target model class (Qwen3.8-Flash-Next / qwen4exp, indexer QSA + top_k)
   only attends to `indexer_top_k` blocks per step. A naive gather of the
   full spilled prefix is linear in context length and is the one thing
   stew675's attendance pool and Strata's resolve exist to avoid.
2. **No overlap / staging.** A gather buffer filled from host over PCIe,
   unhidden, on every step, is the same cost stew675 calls "the whole of its
   cost". Measured copy overhead (00-STATE): ~15 ms/step for 384 MiB at
   PCIe 4.0 — acceptable only if hidden behind compute.
3. **The mirror is unpinned and unread.** Phase 1 allocates a plain malloc
   mirror and nothing reads it back. Pinned, device-mapped host memory
   (mmap + MADV_HUGEPAGE + mlock + hipHostRegister) is what the proven
   designs use; `cudaMallocHost`/cuMemCreate(HOST) mappings cannot be
   prefetched concurrently (30.3 GB/s vs 55.7 GB/s).

Also, minor: the current plan does not know about the MoE cache auto-fill.
The freed VRAM must be left to the cache, and the window sizing must not
fight `--moe-cache-mib` / `borrow_probe`.

## The references, honestly

### Strata (the design reference)

Not a llama.cpp port — a different engine (C++ + Python server). Verified
from `/var/home/zacaj/bin/Strata/engine/include/strata/kernels/kv_stream.hpp`
and its docs. The shape:

- Authoritative K/V lives in **pinned, device-mapped host memory** (UVA).
  VRAM holds `n_slots` pages, one page = one indexer block = 4 cells, all KV
  heads, K and V (4,224 B in int8).
- The page table becomes a **residency map**: `page_table[block]` = slot or -1.
- **`kv_stream_resolve`** (capturable, in-graph): walks the selected ids;
  resident blocks get the call's epoch + clock ref bit; missing blocks are
  claimed (`-1 -> -2`); one victim slot is picked per miss via a **CLOCK
  sweep (second chance)** that never takes a slot the current call uses;
  the page table is re-pointed; then a copy kernel reads the misses **zero-copy
  from host over PCIe** into their slots.
- Readers (`qsa_decode_attn_*`) are **unchanged** — they go through the page
  table as before. Only the resolve is new.
- Writers (`kv_append_*`) write the host copy always, and the slot only if the
  block is resident. **Slots never go stale** — no invalidation pass, no
  double-buffer ping-pong, no CPU copier thread.
- MTP drafter: **static ring** (`block % n_slots`), no resolve, refilled from
  host on resume. Never reads beyond its window.
- Prompt path: separate DMA staging (`kv_stage_from_host` /
  `kv_unstage_to_host`); opt-in `STRATA_KV_PREFETCH=1` overlaps the next
  layer's upload on a side stream (~4-5% prefill win at 32K/64K).
- `--kv-resident` sizes the pool per layer; the floor is one verify window's
  selections (8 queries x 2,051 cells, in whole blocks). `--kv-streaming`
  auto-turns-on from 64K. Costs ~13.7 KB pinned RAM per context token
  (1.7 GB at 128K).
- Evidence: 256k context on 16 GB (int8, 32K resident) ~80 t/s IQ2_XS, 54 t/s
  IQ3_XXS (q4_0); 1M-cell Qwen4-35B native context (3x V100) 110 t/s decode;
  user reports 300k+ working but degrading (~20-25 t/s at 200-250k on a weaker
  machine).
- Note the related but separate `--kv-grow` / elastic K/V (VMM-mapped growth,
  addresses never move): a different feature. Do not conflate.
- Default KV cache type: int8/q4_0 — not fp16. Check before committing.

### stew675/llama-cpp-rdna-boosts (the llama-side reference, unverified at 200k)

A llama.cpp fork (~7k lines, 42 files, weaves into fit/server/MoE code).
Block 0014 "the streamed KV":

- `--kv-window [auto|N]` (growable region + fixed-VRAM window),
  `--kv-attendance-pool`, `--spec-draft-kv-window`, pinned thp mirror
  (mmap + MADV_HUGEPAGE + mlock + hipHostRegister), **staged leading prefix**
  per device (2 slots, ahead=1), FA launcher hands the model the staged
  prefix (device read, not PCIe read).
- **Attendance pool**: cell tables for the indexer-selected subset so only
  `indexer_top_k` entries are read per step — the whole reason it is usable
  for indexer models (QSA).
- Fit advisories in `common/fit.cpp` (what a placement can buy, transport
  region budget).
- Opted-out/default-off; measured 27B dense at 63k on x16 (15.3 -> 24.7 t/s,
  +61%, exact text), not measured beyond that. `--kv-window` implies
  `LLAMA_LOAD_ANON_MLOCK=1`.

### achyudh/llama.cpp (the simple reference)

Page-based host<->VRAM streaming with a dedicated async copy path alongside
compute (from its README, not the internals). Measured at 256k: 10.47 t/s
autoregressive decode, 46.57 t/s with MTP+n-gram; 128k: 28.37 / 80.93 t/s.
CLI surface deliberately matches ours (`--kv-stream`, `--kv-resident-mib`,
plus a decode-specific variant). Wrong for indexer models: it has no notion
of the top_k subset, so it moves whatever prefix it doesn't have resident.

## Recommendation

Do NOT build the Phase 2 plan as sketched. Port the **Strata architecture**
into llama.cpp, reusing the Phase 1 scaffolding:

1. Replace the malloc host mirror with pinned, device-mapped memory
   (mmap + MADV_HUGEPAGE + mlock + hipHostRegister).
2. Grow the KV tensor to full context (unbounded), cap VRAM with a
   per-layer resident pool of N pages.
3. Page table = residency map. Add a resolve step (in-graph or at least
   ahead of attention) that loads exactly the blocks the selection names,
   via CLOCK second-chance eviction, zero-copy from host.
4. MTP/draft ring separate from the target's streaming: static
   `block % n_slots`, refilled from host on resume.
5. Uniform treatment across depths (one code path, not a branch at 64K),
   and no context cap.
6. Integrate with the MoE cache auto-fill (window is a VRAM budget, not a
   competition with the cache; the window lands after `borrow_probe` sizing).

This is explicitly a bigger job than Phase 2 as written. The Phase 1 code
(flags, `llama_kv_stream`, pool sizing, `set_kv_stream`) is kept and reused;
only the gather path is replaced.

## Phase 2 design (2026-12-15, decisions: in-graph ggml op, CUDA+HIP together)

Findings from the tree that shape the port:

- qwen4exp's QSA already hands attention a **per-group row list**: `build_qsa_sel`
  (`src/models/qwen4exp.cpp`) -> `qsa_top_k_rows` -> `sel_rows` (I32 cell ids) ->
  `ggml_flash_attn_ext(..., kv_rows)` -> K/V rows read through `kv_rows`
  (`ggml-cuda/fattn-common.cuh`, `fattn.cu`). The resolve slots in between: the
  op takes `sel_rows` (cell ids over the full context) and returns `slot_rows`
  (row ids into the VRAM pool). Attention and the mask path stay unchanged.
- Block membership (`pool_idxs`, `tail_idxs`) is computed on the host from the cell
  allocator (`llama-memory-hybrid-idx.cpp` ~867), so cells of a logical block are
  **not guaranteed contiguous/aligned**. Therefore the streaming **page is a fixed
  aligned group of cells (`cell / PAGE_CELLS`, PAGE_CELLS = 4 = kpool)**, independent
  of the logical block. Misaligned blocks touch <= 2 pages: correct, just slightly
  more traffic. Resolve works on cell ids -> page ids.
- Writers: `cpy_k`/`cpy_v` (set_rows via `k_idxs`/`v_idxs`) must write the host
  copy always and the pool slot only if the page is resident (Strata's invariant:
  slots never go stale, nothing to invalidate on rejected drafts / seq_rm / shift).
- The indexer's raw+pooled key rows (`get_kpool_access`) are a separate, small
  tensor and stay fully VRAM-resident (not streamed).

Steps (each verifiable on its own):

1. **Host store**: pinned + device-mapped (mmap, MADV_HUGEPAGE, mlock,
   cudaHostRegister/hipHostRegister + `cudaHostGetDevicePointer`) authoritative copy
   sized for the full `n_ctx`; cell allocator back to full `kv_size`; VRAM tensor =
   pool. Writeback path replaced by the dual-write op (step 3).
2. **Residency map** per layer (device): `page_table[n_pages]`, `slot_page`,
   `slot_stamp`, `slot_ref`, `ctl` (epoch/hand/misses/overflow) as in Strata
   `KvStreamMap`; reset on `clear`/`seq_rm`-to-0.
3. **`GGML_OP_KV_STREAM_WRITE`**: set_rows to host copy (always) + slot (if resident).
4. **`GGML_OP_KV_STREAM_RESOLVE`**: one block, CLOCK second-chance, never evict a
   page used this call, claim misses (-1 -> -2), re-point table, then a copy kernel
   reads misses zero-copy from the host pointer into slots; outputs `slot_rows`.
   Floor for pool size = one ubatch's distinct pages (`n_group * (top_k + tail)`);
   overflow flag -> hard error, not silent fallback (explicit settings must fail).
5. **Prompt path**: ubatches that attend dense (no QSA selection) need a staging
   buffer (`kv_stage_from_host` equivalent), opt-in next-layer prefetch later.
6. **MTP drafter ring** (`block % n_slots`) separate from the target.
7. Sizing: the pool is `--kv-resident-tokens` cells per layer; its bytes are accounted before MoE cache auto-fill (`borrow_probe`).

CLI (2026-12-15): `--kv-stream` and `--kv-resident-mib` are replaced by one flag,
`--kv-resident-tokens N` (env `LLAMA_ARG_KV_RESIDENT_TOKENS`): context tokens whose KV
stays in VRAM; it implies streaming. Non-QSA models (anything but qwen4exp with an
indexer) throw at `create_memory`, as does `-fa off`. The MTP draft context is exempt
(resident until the ring lands).

### Step 1-2 status (2026-12-18)

Landed uncommitted: pinned+mapped host store (`llama_kv_stream`), per-layer residency map
(one I32 tensor per layer in VRAM: page_table / slot_page / slot_stamp / slot_ref / miss_page /
miss_slot / ctl, layout in `llama-kv-stream.h`), `reset_map()` on `llama_kv_cache::clear()`,
pool rounded up to whole 4-cell pages. Verified on QFN IQ3_XXS: loads, map round-trips on device.
Nothing reads the map yet.

Hazards found while designing the map, for steps 3-4:
- **K-shift / context shift** (`seq_add`/`seq_div`) rewrites K in place on the VRAM tensor only; the host
  copy would go stale. Either hard-error `--context-shift` with streaming, or run the shift on the host store.
- **State save/restore** (`llama_state_seq_*`, prompt-cache checkpoints) reads/writes the K/V tensors via
  `ggml_backend_tensor_get/set`: must go through the host store, else it saves only the resident pool.
- The slot invariant makes `seq_rm`/rejected drafts free, and also makes `clear()`'s reset optional
  (it only drops residency + counters).

Refusals while streaming (2026-12-18), each a TODO once the streaming itself is proven:
- `--context-shift`: arg error (Qwen already reports "KV cache shifting is not supported", `get_can_shift()` is also
  false when streaming).
- Context checkpoints / prompt cache / any `llama_state_seq_*`: refused at first; implemented 2026-12-23, see below.

### Step 3 status (2026-12-23)

`cpy_k`/`cpy_v` of a streamed cache now end in `ggml_internal_kv_stream_write` (CUDA/HIP, `internal-ops.cu`): stock
`set_rows` quantizes into a scratch tensor, the op copies the raw rows to the host store (always) and to the page's
slot (if resident). Works for every KV type; costs one scratch tensor per K/V and gives up the RoPE-into-K-cache
fusion. While the allocator is capped the map is the identity (page i = slot i); step 4 replaces that with the
empty map and uncaps. The pool is rounded up to a multiple of 256 cells (graphs pad the attended count to it).

`LLAMA_KV_STREAM_VERIFY=1` compares host store and VRAM tensors when the cache is destroyed. QFN IQ3_XXS, 2634-token
prompt + 96 greedy tokens, ctx 8192, 4096 resident: text identical to non-streaming, 65304 rows written, 0 differ;
decode 33.4 t/s both, prefill 362 -> 354 t/s. Not tested: CUDA build, MTP drafting, `--parallel > 1`.

Streaming needs one KV stream (`--kv-unified` or one sequence), else it errors.

### Step 4 sizing: prompt ubatches cannot go through resolve (2026-12-23)

QFN: `indexer_top_k` 2048 = 512 blocks of 4 cells, + up to 3 tail cells. `sel_group` gives each token its own row
list for decode (<= 8 tokens per seq) and one list per 8 tokens for prompts, holding the union of the group's picks.

- 1 decode token: ~2,051 cells (~513 pages if blocks are page-aligned, up to ~2x if not).
- 8 draft-verify tokens: up to ~16.4k cells worst case (Strata's `--kv-resident` floor).
- 4096-token prompt ubatch: 512 lists of up to ~16k cells each; their union is effectively the whole context.

So no small pool can hold a prompt ubatch's selection, and reading K/V zero-copy from the flash attention kernel would
move GBs over PCIe per layer. Proposed split:

- **4a, staging**: a graph op copies one layer's K and V, `[0, n_kv)`, from the host store into a compute-buffer
  tensor; attention reads that with the cell ids unchanged (Strata's `kv_stage_from_host`). gallocr reuses the buffer
  across layers, so VRAM = one layer's K/V (~1.1 KB/cell q8_0: ~220 MiB at 200k, against ~2.6 GiB resident). This
  alone lifts the context cap. Decode through it copies every layer's whole KV per token, so it is slow there.
- **4b, resolve**: CLOCK resolve into the pool for decode/draft ubatches only.

Also found: Phase 1 shrinks the **indexer** key cache to the pool size too (`creating indexer KV cache, size = pool`).
Uncapping must keep it at the full context; only the attention K/V tensors become the pool.

### Step 4a status (2026-12-23): staging, context no longer capped

The cell allocator (and the indexer cache) span the full context; only the attention K/V tensors are the pool
(`n_rows` / `attn_kv_rows` through the kv cache and hybrid constructors). While `n_kv` <= pool rows attention views the
pool as before; beyond that `ggml_internal_kv_stream_stage` DMAs `[0, n_kv)` of the layer from the host store into a
compute-buffer tensor (decode and prompt alike until 4b).

- 1024-cell pool, 2634-token prompt: greedy text identical to non-streaming.
- code-25k (32.7k prompt), ctx 40960, 4096 resident: prefill 956 t/s (951 without streaming), decode 23.2 t/s (40.6):
  the per-token whole-prefix copy that 4b removes. MoE cache 11.98 vs 11.58 GiB.

### Step 4b status (2026-12-23): resolve for one-token row lists

Needs row-list flash attention, which upstream only has on NVIDIA; on RDNA3 it comes from upstream PR #35400 (commit
`5bbaf06c1`). Without it the probe silently (one warning) falls back to the dense mask and resolve never runs: check the
"N resolves" counter of the verify line.

`ggml_internal_kv_stream_resolve` (mark, CLOCK evict, fill from host, remap) rewrites `sel_rows` to pool rows when
`n_group == 1` and the lists are sure to fit: per list `2*(indexer_top_k/kpool) + kpool` pages (1028 for QFN, so
`--kv-resident-tokens` >= 4352 for one token; several draft tokens need that times the count). Otherwise: staging.
The server clears the cache after a request, so the verify compare also runs at every clear.

- Greedy text identical to non-streaming (row lists on), 2.6k and 22.7k prompts; 0 differing rows.
- code-25k, ctx 40960, 4352 resident: prefill 970 t/s, decode 35.1 (37.0 not streaming, 23.2 staging only); MoE cache
  +0.4 GiB; ~94 pages loaded per step per layer.
- Row lists on/off A/B on one build (no streaming, ABBA, `LLAMA_KV_ROWS_DISABLE=1`): decode 37.7/37.8 vs 37.4/37.1
  t/s, prefill 970/961 vs 893/891: row lists are not slower, leave them on. The 40.6 t/s measured before PR #35400
  did not reproduce with the dense mask on the later build (unexplained).
- MTP (`draft-mtp`, n-max 4, p-min 0.5; 22.7k prompt, 300 greedy tokens, ctx 40960): output and acceptance
  (222/274) identical to non-streaming; 68.4 t/s at 20736 resident (68.8 without), 56.7 at 4352 where verify steps
  fall back to staging. The draft context's K/V stays resident.
- Same at temperature 1.0 (fixed seeds, 600 tokens): identical text and acceptance (458/519) in all arms; 75.3 t/s
  without streaming, 79.2 at 20736, 64.3 at 4352 (one run each).
- Parallel slots and the CUDA build untested.

### State save/restore (2026-12-23)

The refusals for checkpoints, the prompt cache and `llama_state_*` are gone.

- Context checkpoints save with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`, which writes nothing for an attention cache
  without SWA, so they never touched the streamed K/V. The old guard sat above that early return.
- Full saves (prompt cache, state files) serialize K/V from the host store, which holds every cell.
- Restores write the host store only and `reset_map()` first: slots are never dirty, so dropping residency is enough
  and pages load again on demand.
- The `llama_state_*` entry points `synchronize()` first, since the host store is read and written directly.

Test: QFN IQ3_XXS, MTP, ctx 40960, `--ctx-checkpoints 32 --cache-ram -1 --checkpoint-min-step 2000`, greedy. Four
requests in one server (first; same context with another question; unrelated context; the first again from the
prompt cache). Without streaming, 20736 and 4352 resident gave identical text and identical reused/read token
counts. The verify hook found 0 differing rows at 20736 (209944 compared). At 4352 it logs nothing, because MTP
verify steps don't fit the resolve there and everything is staged.

| decode t/s | first | checkpoint | other | from cache |
|---|---|---|---|---|
| no streaming | 42.1 | 68.0 | 58.0 | 70.2 |
| 20736 resident | 42.2 | 66.6 | 55.4 | 68.3 |
| 4352 resident | 38.1 | 60.1 | 46.2 | 59.1 |

Not tested: `llama_state_save_file` / slot save and restore endpoints (same code path), parallel slots.

### Tighter resolve fit check (2026-12-23)

The resolve used to assume every picked 4-cell indexer block straddles two KV pages, so MTP's 5-token verify needed
about 20700 resident cells. When every block's cells share one aligned page (the normal, unfragmented cache;
`get_kpool_in_pages()`, checked on the host at graph build and part of graph reuse) it now budgets one page per block:
about 10300 cells for 5 tokens. Otherwise see the fix below.

QFN IQ3_XXS, MTP, ctx 40960, greedy, 22711-token prompt, 300 tokens: identical text and acceptance (222/274).

| resident | decode t/s | pages loaded (layer 0) | K/V pool |
|---|---|---|---|
| no streaming | 70.1 | - | - |
| 16384 | 68.7 | 6192 | ~204 MiB |
| 11008 | 68.6 | 11475 | ~137 MiB |

Verify hook: 77 resolves, 0 differing rows. The checkpoint / prompt cache test also matched at 16384.

## Indexer cache (qwen4exp / glm5-next k-pool)

Today each cell holds `raw key(s) | pooled key` in VRAM (q8_0, 272 B/cell/layer for QFN, ~816 MiB at 262144). The raw
half is read only to pool a block; only one pooled slot in kpool is ever used.

1. **Compact the pooled keys** (streaming or not): their own tensor per layer, one slot per block. The host keeps the
   map "last cell of a block -> slot"; `set_input_kpool` passes slot numbers where it passed cell numbers. A slot lives
   as long as its cell ends a block, the lifetime the pooled row had, so the re-pool rules are unchanged.
   262144: ~510 MiB.
2. **Raw keys in host RAM when streaming**: written through the KV stream write op, read back for the few blocks a
   ubatch pools. 262144: ~102 MiB VRAM, ~400 MiB RAM.

Checkpoints and the prompt cache serialize the raw keys only; a restore already stales the blocks, which re-pools them.

### Step 1 status (2026-12-23)

Done: `get_mem_pool()` (pooled keys, one slot per block, `kpool_` buffers), slot map in the k-pool layout.
QFN at 40960: indexer cache 127.5 MiB -> 63.8 (raw) + 17.9 (pooled); extrapolated ~512 MiB at 262144.

Tests (`--lazy-mode on` to keep the PLE table out of RAM): `test-llama-archs` qwen4exp + glm5-next pass; MTP, context
checkpoints and prompt cache give the pre-change text with and without streaming; four concurrent slots match it
without streaming, and with 16384 resident match the previous commit exactly.

Open: four slots with streaming differ from four slots without in 3 of 8 answers (capitalisation / bold), the same
with and without this step. Unexplained: the concurrent test is timing sensitive (a non-streaming run also differed
once), so it does not show whether streaming with several sequences is exact.

### Unaligned blocks, several sequences (2026-12-23)

Sequences decoding together interleave their cells, so a block (4 cells in sequence order) can span 4 pages, not 2:
`can_resolve` now budgets one page per cell when blocks are unaligned (2052 pages per list). The old figure could have
approved a resolve larger than the pool.

Fixed-batch test (`llama-parallel`, deterministic batches, greedy), same responses as without streaming:
- 2 sequences, ~22K cells, 16640 resident: 201 resolves, 9812 pages loaded, 0 differing rows.
- 4 sequences, ~23K cells, 11008 resident, with and without a shared system prompt: nearly all staged.

So the 3-of-8 difference in the server's four-slot test is most likely batch timing, not streaming. With 4 unaligned
sequences a resolve needs ~33K resident cells; a bound from the actual cells would lower that.


### Long context (2026-12-23)

`bench.py run p125` (153739 prompt tokens, 600 max), QFN IQ3_XXS MTP, `--ctx-size 163840 --lazy-mode on`, temp 0,
one run per arm. A second greedy request (321 output tokens) gave identical text in all three; verify hook 0 differing
rows.

| resident | attention K/V VRAM | MoE cache | expert hit | decode t/s | prefill t/s | resolves / pages loaded |
|---|---|---|---|---|---|---|
| no streaming | 2040 MiB | 11190 MiB | 83.1% | 52.5 | 827 | - |
| 16384 | 204 MiB | 12844 MiB | 85.5% | 54.2 | 832 | 259 / 46338 |
| 11008 | 137 MiB | 12908 MiB | 85.6% | 55.0 | 812 | 259 / 64463 |

Indexer cache measured at 163840: 255 (raw) + 65.7 (pooled) MiB. Step 2 would free the 255 MiB (~408 at 262144).

### Overflow check (2026-12-23)

A resolve that finds more pages than the pool holds raises a word in pinned host memory (and no longer leaves the
page claimed, which kept it from ever loading again). `llama_context::synchronize()`, which runs before any output is
read, aborts on it. Test hooks: `LLAMA_KV_STREAM_FORCE_RESOLVE=1` skips the fit check,
`LLAMA_KV_STREAM_VERIFY=1` compares the pool with the host store.


### Two server slots (2026-12-23)

QFN MTP, `--parallel 2`, ctx 81920, two ~34.6K-token prompts, temp 0, one run per arm. Five requests (both at once,
both again from cache with a new question, one alone) gave the same text at 16384 and 24576 resident as without
streaming.

| decode t/s | no streaming | 16384 | 24576 |
|---|---|---|---|
| second slot of the first pair (decoding beside the other) | 41.0 | 29.1 | 30.2 |
| cached request beside the other slot's prompt | 83.1 | 47.2 | 47.9 |
| one request alone | 86.4 | 80.6 | 85.6 |

The slowdown with both slots busy is, we believe, staging: interleaved cells are unaligned, so MTP's lists don't fit
the resolve at these sizes.

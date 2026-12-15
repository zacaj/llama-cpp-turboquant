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

# 05 — Expert uploads and prefill

> **Status (hindsight, 2026-12-02): decode part LANDED with [01](01-moe-cache-host-roundtrips.md).
> Prefill is still open and has never been profiled.**
> Prefill at 570–590 t/s against Strata's 1,690–1,950 is the largest *unexamined* gap left in this
> directory — everything else has at least been measured. The causes listed below are still guesses.
> The double-buffering fix would help any CPU-offloaded MoE model in llama, not just QFN.

## Decode: uploads that don't overlap compute

**Cost:** ~1.7 ms/token (llama 1.9 vs Strata 0.25 ms/token of copy time not overlapped with kernels).

Missing experts are uploaded in the middle of the layer that needs them, right after the host round trip
([01](01-moe-cache-host-roundtrips.md)), so the GPU waits for them. Measured host→device rate: ~27–28.6 GB/s.

Strata spent only 62 ms on H2D copies in the whole 150-token window (909 copies; bytes not measured). Its expert cache adapts between steps
(`--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97`), so uploads happen off the critical path.

`--moe-cache-cpu-share` (computing part of the misses on the CPU instead of uploading them) did not help: share 0 gave
36.3 t/s at 89% hits, share 0.95 gave 30.4 t/s at 81% (MTP, 9280 MiB cache, moe-cache-tune).

The fix comes with 01: upload between steps, and read rare misses directly from pinned host memory.

## Prefill: PROFILED 2026-12-02 — structural, and the cause is confirmed

`prof-prefill.sh nospec args-nospec`, one **cold** 9,356-token prefill (nonce-prefixed so no prefix
cache applies), `args-nospec` (no drafting, `-ub 2048`, `--moe-cache-mib 12000`), rocprofv3.
**481.65 t/s profiled** (README's 570–590 is unprofiled at 68K; expect ~20% profiler cost).

| of 19,462 ms wall | ms | share |
|---|---|---|
| GPU kernels busy | 6,063 | **31%** |
| **H2D expert uploads** | **7,996** | **41%** |
| neither (idle) | 5,434 | 28% |

**The uploads do not overlap compute at all: 9 ms of 7,996 ms, 0.1%.** This doc's hypothesis is
confirmed exactly, and quantified:

- **87,199 H2D copies** over ~5 ubatches × 48 layers = **363 copies per layer per ubatch** (of 512
  experts). At 2048 tokens × top-8 every expert is selected, so the ~12 GiB cache thrashes
  completely — **at prefill the expert cache is the wrong structure by construction**, not merely
  mis-tuned.
- **Effective bandwidth 12.6 GB/s** (93.7 GiB assuming ~1.1 MiB each) against the **27–28.6 GB/s**
  this doc measured as achievable — a 2.2× shortfall caused by copy granularity: median copy 51 µs
  with a **median 49.4 µs gap between consecutive copies**. The upload loop is launch-bound, not
  bandwidth-bound.
- **1,390 `hipStreamSynchronize` totalling 17,901 ms of host-blocked time** = ~5.8 per layer per
  ubatch. **Prefill never got [01](01-moe-cache-host-roundtrips.md)'s device-side lookup** — the
  per-MoE-layer host round trip that was removed from decode is still here.

### Corrections to the above (same day, after following it up)

Three of the claims in that section are wrong or unproven. Keeping them next to the claim rather than
appending at the end, which is the mistake doc 11 made.

1. **"12.6 GB/s" is wrong.** It assumed ~1.1 MiB per copy. The real size is ~1.665 MiB per expert per
   layer across the three expert tensors (40,925 MiB of host experts / 48 layers / 512 experts), so
   the implied rate is **~19 GB/s** against ~27 achievable. A shortfall, but not 2.2×.
2. **The code path named is wrong, and coalescing already exists.** A probe
   (`LLAMA_MOE_FILL_PROBE=1`) in `llama-moe-cache.cpp`'s fill loop proved that loop **never runs
   during prefill** — it fired only for a 17-token tail chunk at startup. Prefill goes through
   `llama_context::sched_copy_experts` (`src/llama-context.cpp:3360`), which already groups
   consecutive experts for both the cache reads (D2D) and the host uploads (H2D). So "add
   coalescing" / "contiguous slot allocation" was aimed at dead code.
3. **"0.1% overlap" may be a profiler artifact.** rocprofv3 logs
   `[queue-intercept] replacing hsa_amd_queue_create queue with a system-memory InterceptQueue`,
   which can serialize copies against kernels. Unresolved; see the ubatch result below.

**The ubatch sweep, which is what actually tests the bytes model** (unprofiled, 22,962-token cold
prefill, cache VRAM traded for the bigger ubatch since the cache is near-useless at prefill):

| arm | prefill t/s | vs base |
|---|---|---|
| `-ub 2048`, cache 12000 | 645.6 | — |
| `-ub 4096`, cache 9000 | 765.0 | +18.5% |
| `-ub 8192`, cache 6000 | 783.6 | +21.4% |

2048 → 8192 cuts the ubatch count 4×; the smaller cache raises the uploaded fraction from ~29% to
~85% resident-miss, so net expert traffic still falls ~3.3×. **It bought 21%.** So expert traffic is
**not** the dominant term in prefill, and the "28 GiB per ubatch dominates" model is wrong.

Note also the profiler cost here: 645.6 t/s unprofiled vs 483.3 profiled on the same arm, **−25%**.

### `-ub 4096` is worth +20.4% for free, but it costs VRAM headroom (SUPERSEDED: borrowing, below)

The earlier sweep traded MoE-cache VRAM for the bigger ubatch, which would cost decode hit rate.
Re-run in the **production MTP config** (`args-mtp68k`, drafter loaded, `LLAMA_Q8_1_PRODUCER_ROWS=8`)
with **the cache left at 11000**, 22,962-token cold prefill:

| `-ub` | prefill t/s | VRAM used |
|---|---|---|
| 2048 (today) | 580.2 | 19,164 MiB |
| **4096** | **698.7 (+20.4%)** | 19,982 MiB |
| 8192 | out of memory | — |

**The cache shrink contributed nothing** — the whole gain is the ubatch, and it needs no cache
change, so there is no decode cost. But it spends **818 MiB** of a 20,480 MiB card, leaving ~500 MiB.
The README keeps the cache at 11000 deliberately for display headroom, and this GPU also drives the
desktop and the squint mirrors. Tested for prefill throughput; **not** tested for surviving a long
session beside the desktop. Promoting it to `models.yaml` is a headroom judgement, not a perf one.

Cheaper variant if headroom is wanted back: `-ub 4096` with `--moe-cache-mib` ~10200 returns VRAM to
today's level for a ~7% smaller cache; the decode cost of that is unmeasured, though
`args-p0-c10600`..`c12600` exist for exactly this sweep (doc 08).

### The ubatch saturates at 8192, so Strata's 32k chunk is NOT the lever (borrowing: see the next section)

Strata runs `--prefill auto` = a **32768**-token chunk on this card
(`engine/include/strata/core/gfx11_extra.hpp:149`: unset -> 32768 for discrete RDNA3 on Linux; the
engine's generic default is 8192, `platform/host_limits.hpp:22`). It affords that by **borrowing the
expert cache**, `engine/src/program/generate.cpp:1000`:

> *"the prompt path borrows the top expert-cache slots for its buffers and refills them after the
> prompt (default); `--no-prefill-borrow` reserves the buffers' VRAM for the whole session instead"*
> ... *"THE PROMPT PATH'S BUFFERS ARE BORROWED FROM THE CACHE, NOT WITHHELD BESIDE IT. With borrowing
> the cache is sized first and at full size, and the prompt path is laid out in the tail of it
> (`Prefill::relayout`), so it withholds no VRAM of its own."*

(Borrowing needs an expert profile: `pf_borrow = !o.no_prefill_borrow && !o.expert_profile.empty()`,
since the refill has to know what to put back.)

The loan was faked statically here - raise `-ub`, drop `--moe-cache-mib` - to find out what prefill
speed a big chunk can actually reach. `args-nospec`, 22,962-token cold prefill:

| `-ub` | cache | prefill t/s | VRAM |
|---|---|---|---|
| 2048 | 12000 | 645.6 | — |
| 4096 | 11000 | 724.8 | 18,746 MiB |
| 4096 | 2000 | 760.4 | 9,789 MiB |
| **8192** | 2000 | **805.4** (peak) | 11,543 MiB |
| 16384 | 1000 | 755.7 | 14,306 MiB |
| 32768 | 1000 | out of memory | — |

1. **Prefill saturates at 8192 and then declines.** Peak ~805 t/s against Strata's 1,690-1,950, so
   **the ubatch is not the lever** - still 2.1-2.4x away at the optimum.
2. **The expert cache is irrelevant to prefill**, measured cleanly at fixed ubatch for the first time:
   4096 at cache 11000 = 724.8 vs at cache 2000 = 760.4. Dropping 9 GiB did not hurt.
3. **Prompt buffers cost ~0.449 MiB/token** (solving the 4096/2000 and 16384/1000 arms:
   `9789 = X + 2000 + 4096b`, `14306 = X + 1000 + 16384b` -> b = 0.449, X = 5,950). 32768 therefore
   needs ~21.7 GiB: **impossible on a 20 GiB card however the VRAM is shuffled.**

**Conclusion: do not implement prefill borrowing.** `-ub 4096` already gives +20.4% with no cache
sacrifice; borrowing would only buy the 4096 -> 8192 step (~+11%) for a feature that has to reserve
and refill cache slots. Strata's 32k chunk is a *consequence* of its much leaner per-token prompt
buffers, not the cause of its prefill speed - copying the number would be cargo-culting a benefit
that saturates 4x earlier here. **(Reversed 2026-12-06 for the 4096 step: see below.)**

### BUILT AND MEASURED 2026-12-06: borrowing works — ub4096 prefill at ub2048's VRAM (`cee858aeb`)

> **Status update (2026-12-07):** the bench config is now `--moe-borrow-ub 512` (not 2048), with cache 10,960 MiB
> (`cbdd93c94`). Borrowing at 512 gives cold prefill 794–842 t/s and a normal-slot buffer of 995 MiB. The mid-size
> re-pool bound and the borrow-8 fault fix are in [12](12-moe-cache-misses-and-vram.md). The numbers below are the
> ub2048 measurements, kept for the record.

The conclusion of the section above was wrong about the cost side: borrowing is not about the
4096 -> 8192 step, it is about getting `-ub 4096` **without** its +818 MiB. Built as
`--moe-borrow-ub N` (opt-in): ubatches of more than N tokens run in their own graph slot
(`GSLOT_BIG`), whose device compute buffer is carved from the banks of the **last MoE cache groups**.

How it works, and why it is small:
- **Whole groups, no relayout.** The cache has 10 groups here (1-8 layers each, ~0.23 GiB/layer). All
  groups' banks are now allocated first, in group order, so the last groups form one contiguous range;
  `borrow_range` takes groups from the end until the range covers the requested size. At ub4096 it
  borrows **2793.6 MiB (11 layers) for a 2044.9 MiB buffer**.
- **Large batches only read the cache** (`copy_experts`, guarded by the slot maps), so emptying a
  group's slot maps is all it takes for prefill to skip it - no data moves.
- **Ordering is the whole risk.** Before the large graph is *allocated* (allocation already writes:
  `init_tensor` pads quantized tensors), `set_borrowed(true)` waits for the last graph, replays its
  device-lookup logs (they can re-fill slots), finishes the swap uploads, then empties the borrowed
  groups. After the large graphs, `set_borrowed(false)` syncs and resets their memory to the
  empty-slot state (zeros, unit input scales). Decode refills them through misses and swaps.
- **Backend type check.** The wrapped buffer type keeps the device buft's functions and context (so
  `supports_buft` accepts it), but the borrowed *buffer* must report the real device buft:
  `ggml_backend_cuda_set_tensor_async` compares `buf->buft` by pointer (first build aborted there).

`ub.sh` A/B, code-25k, MTP config, cache 11000 both, 2 rounds (`~/tmp/llama-ab/borrow/`):

| | ub2048 | ub4096 + `--moe-borrow-ub 2048` |
|---|---|---|
| cold prefill (r1 / r2) | 630.1 / 591.3 t/s | **749.7 / 822.1** (+27%) |
| early edit | 680.1 / 664.9 | **809.0 / 814.6** |
| late edit (wall) | **5.76 / 4.78 s** (91.6% reused) | 6.81 / 6.62 s (83.3%) |
| decode code / prose (wtd, r1) | 72.2 / 62.6 | 77.9 / 62.5 |
| small-ubatch hit rate | 84.3 / 83.8% | 84.0 / 83.7% |

Decode and hit rate are unchanged: ~23% of the cache is emptied per prompt and refilled within a few
graphs (256 swaps each). Compare the static ub4096 sweep (ub sweep, cache 10000): 70.8 / 55.3 decode,
hit rate 81.5%.

**Open: the late edit regresses.** Checkpoint tail spacing is `n_ubatch/8`, so ub4096 reuses 83.3% vs
91.6%; `LLAMA_CKPT_BREAK_TAIL_MIN=256` had no effect (unverified that it is the right knob).

**VRAM, measured after a full-size warmup** (`vramgrow.sh`, peak over load / prefill / decode):
ub2048 20,226 MiB, ub4096 + borrow 20,386 MiB - the borrow costs **~160 MiB**, not 818. Earlier
"VRAM used" numbers were read before the graph slots and backend pools reached size, so they
understate the peak by 290+ MiB (trap 13 in 00).


### The real prefill lever so far: context checkpoints break the batch, and every break re-uploads all experts

`--ctx-checkpoints` makes the server **truncate the prompt batch at user-message starts** so a
checkpoint can be taken there (`tools/server/server-context.cpp:4505`):

```c
// break at the last user message, or at user messages at least min step past the last checkpoint
if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
    if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + min_step) {
        break;
    }
}
```

**Every chunk re-uploads the whole expert set (~28 GiB) regardless of its size**, so a 17- or
47-token chunk costs as much PCIe traffic as a full one. That is what makes the breaks expensive.

Measured, 22,962-token cold prefill, `args-nospec`, **expert cache left at 11000** (so no decode cost).
**These are diagnostic, not a recommended config** - see the reuse measurement below, which rules
`ckpt 0` out:

| `-ub` | `--ctx-checkpoints` | prefill t/s | VRAM | chunk deltas |
|---|---|---|---|---|
| 2048 | 32 (today) | 654.6 | 18,354 MiB | 1894, 2048, 1981, **47**, 2048, ... (16 chunks) |
| 2048 | **0** | **731.8 (+11.8%)** | **18,325 MiB** | clean 2048s |
| 4096 | 0 | **935.1 (+42.9%)** | 19,163 MiB | clean 4096s |
| 4096 | 4 | 790.8 | 19,309 MiB | still fragmented |
| 6144 | 0 | **1005.7 (+53.6%)** | 20,083 MiB | clean 6144s |

- **`ckpt 0` at `-ub 2048` is +11.8% for zero VRAM change.** Checkpoints are allocated lazily, not
  reserved, so they cost ~nothing upfront (an earlier note here claimed 3.6 GiB reserved: wrong).
- **A middle count does not work**: `ckpt 4` is barely better than 32, because checkpoints are placed
  at user-message boundaries regardless of the cap.
- Combined with a bigger ubatch the gain reaches **+53.6%**, still without touching the expert cache,
  but `-ub 6144` leaves only ~400 MiB of headroom.

### DO NOT SET `--ctx-checkpoints 0`: it disables prompt-cache reuse entirely (measured)

Three requests in sequence, `-ub 4096`, 12,428-token prompt; `prompt_n` is tokens actually processed:

| | `ckpt 32` | `ckpt 0` |
|---|---|---|
| 1. cold | 12,428 tok / 15,599 ms | 12,428 / 14,936 ms |
| 2. **extension (append a turn)** | **17 tok / 240 ms** (99.9% reused) | **12,441 / 13,192 ms (0% reused)** |
| 3. divergence (edit an early message) | 10,618 / 12,829 ms (14.6%) | 12,435 / 13,184 ms (0%) |

**A follow-up turn goes 240 ms -> 13,192 ms, 55x slower.** That dwarfs the +11.8% to +53.6% on cold
prefill, so the table above is **not** a config recommendation.

An earlier note here said "appending to a cached prompt does not need them" - **wrong, and it was
inferred from the restore path rather than measured.** For a hybrid model, reusing a prefix requires
restoring the **GDN recurrent state at that exact position**, and the state has since advanced past
it; the checkpoint is the only thing holding it. A pure-attention model can reuse a prefix by
truncating KV, so it needs no snapshot - this model cannot. **Prompt caching here *is* checkpoints.**

Consequence for priorities: with 99.9% reuse on appends, cold prefill only costs the **first** message
of a conversation (and divergent prompts, which reuse ~15%). The README's p50 bench is served warm
after its first run. So prefill speed matters less for interactive use than the 3.1x gap suggests -
worth weighing before spending more on it.

**The surgical fix is now the only path**, since `ckpt 0` is off the table: keep checkpoints but stop
taking 17-token chunks (see below).

**Surgical fix, not yet built:** only break at a user start once the batch has accumulated at least
some fraction of `n_ubatch`, deferring the checkpoint to the next opportunity instead of taking a
17-token chunk. A checkpoint placed slightly later still serves reuse (it covers less of the prompt,
it does not break); this would keep checkpoints and most of the gain.

### Resolution: it is the overlap, and the ceiling is compute

Both arms profiled, 22,962-token cold prefill. **Zero overlap is confirmed independently of the
profiler**: unprofiled wall matches profiled `compute + copy` within 4–7% in both arms
(35.6 vs 34.3 s; 29.3 vs 27.3 s). Were the copies overlapped, the wall would track `max()` not
`sum()`. So correction 3 above is withdrawn — rocprofv3 adds idle, not serialization.

| | ub 2048 / c12000 | ub 8192 / c6000 |
|---|---|---|
| kernels busy | 16,031 ms | **16,893** |
| H2D | 228,709 copies / 18,107 ms | 109,264 / **10,271** |
| idle | 13,283 | 7,104 |
| unprofiled wall | 35,565 | 29,305 |

The bytes model was directionally right — H2D time halved — but cannot give 2×, because **compute is
the larger term** (16.9 of 27.3 s accounted). Hence +21% rather than +100%.

**So the one fix that matters is the double-buffering this doc proposed originally**: overlap a
layer's upload with the previous layer's matmul. With copies fully hidden, prefill → ~16.9 s =
**~1,359 t/s**, i.e. ~2.1× from the banked `-ub 8192` baseline and ~1.25–1.4× of Strata. The machinery
exists: `devices[id].upload` is already a second backend on its own stream
(`llama-moe-cache.cpp:622`, *"its own stream, so they overlap the graphs"*), used today only for
between-graph swaps. The prefill uploads are issued from
`llama_context::sched_copy_experts` (`src/llama-context.cpp:3424`) on the compute backend instead.

Residual after that is prefill compute: `mul_mat_q` 5.6 s, `flash_attn_ext` 2.5 s,
~~`concat_state_update_f32` 1.33 s~~ **fixed, see below**, `mm_ids_helper` 0.86 s.

**Note the target this sets.** Strata's *whole* prefill is 11.8-13.6 s for 22,962 tokens
(1,690-1,950 t/s); llama's **compute alone** was 16.9 s. So perfect overlap lands llama at
~1,359 t/s and still leaves 1.24-1.43x, with the residual being compute. Overlap is necessary but
not sufficient.

### `concat_state_update_f32`: a transposed read, fixed (4.2x on the kernel)

The GDN conv-state update read its `b` operand - the new tokens - from a transposed view:
**b[1779, 10240] with `nb0` = 10240 floats and `nb1` = 1**. The flat kernel maps consecutive threads
along dim 0, so every thread of a warp read a different cache line: 139 MiB in ~3.3 ms, **46 GB/s**.
`a` is required contiguous in dim 0 by the existing guard, but `b` is read with an explicit `sb0`,
which is how the strided case slipped through.

Fixed by moving each 32x32 tile through LDS (read mapped along i1 where `b` is contiguous, write
mapped along i0 where the output and new state are contiguous), `ggml/src/ggml-cuda/concat.cu`,
committed as `eaba8a3ed` on `gsched`:

| | calls | total | per call |
|---|---|---|---|
| `concat_state_update_f32` | 407 | 1,329.7 ms | 3,267 µs |
| `concat_state_update_tiled_f32` | 333 | **316.0 ms** | **948.9 µs** |

**4.2x on total kernel time** (−1,013 ms; the 74 remaining flat calls are the small shapes, 0.3 ms),
187 GB/s effective. Whole-prefill compute **16,893 → 15,956 ms (−5.5%)**, profiled prefill
668.0 → 687.4 t/s. Still only ~23% of peak bandwidth, so more is available.

Output is **bit-identical** (md5 of generated text matches across interleaved A/B arms) - the valid
gate for pure data movement, unlike the tiling changes in doc 11. Taken only for
`n0 >= 32 && n1 >= 32` and a strided `b`, so decode (n0 = 5 or 11 here) keeps the flat kernel.
`LLAMA_CONCAT_SU_TILED=0` forces the old path.

**Worth checking elsewhere:** the same strided-operand pattern may affect other ggml elementwise
kernels that accept arbitrary `nb[0]`.

### `mm_ids_helper`: 856 ms, one warp per expert re-scanning every token (open)

`ggml/src/ggml-cuda/mmid.cu`. Not a strided read - a shape mismatch with prefill:

```c
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)   // 32 threads per block
const int expert = blockIdx.x;                             // one block per expert
for (; it < n_tokens && ...; ++it)                         // each block scans ALL tokens
```

**One warp per expert, and every expert block re-scans the whole ids array**: O(n_expert x n_tokens
x n_expert_used) = 512 x 1779 x 8 ~= 7.3M id reads per call, run by only 512 x 32 = 16K threads -
very low occupancy on an 84-CU card. The design is right for decode (n_tokens 1-5, which is where it
normally runs); at prefill it does 512x redundant scans. 1,407 calls x 608 us = **856 ms**, 5.4% of
prefill compute.

Not attempted: fixing it means restructuring upstream index logic where the `nex_prev` ordering has
to stay exact, and the payoff is bounded at 5.4%. A prefill-only variant (one block per token range,
experts in registers) is the obvious shape if it is ever worth it.

`convert_unary_cont_vec4` (513 ms, 3,830 calls, 134 us) is already contiguous and vectorised by its
name and was not investigated further.

### Why there is no overlap: ONE shared staging buffer (measured)

`LLAMA_EXPERT_DST_PROBE` printed the staging tensor each expert copy writes into. Across 40 distinct
source tensors there are **2 unique `dst` pointers**:

```
blk.0.ffn_gate_exps  dst=0x7f671a948280 231.2MiB    blk.1.ffn_gate_exps  dst=0x7f671a948280
blk.0.ffn_up_exps    dst=0x7f671a948280              blk.1.ffn_up_exps    dst=0x7f671a948280
blk.0.ffn_down_exps  dst=0x7f671d4b6e80 450.0MiB    blk.1.ffn_down_exps  dst=0x7f671d4b6e80
```

One buffer shared by **gate and up across all 48 layers**, a second for **down**. So the scheduler's
full drain before every copy (`ggml-backend.cpp` ~2045, *"wait for the split backend to finish using
the input before overwriting it"*) is **load-bearing, not an oversight** - there is one buffer to
overwrite. That is why overlap measures 0.1%.

**This kills the cheap version of the fix.** Enabling the scheduler's copy slots + events (blocked
today by `model.n_devices() > 1 && ... && cparams.moe_cache_size == 0` at `llama-context.cpp:577`)
would not help on its own: events cannot conjure a second buffer. Real double-buffering has to come
first. (An earlier note here guessed slots+events might be most of the fix: wrong.)

**Cheapest useful step:** gate and up share a buffer *within* a layer too, so each layer runs
`copy gate -> mm gate -> copy up -> mm up -> copy down -> mm down`, fully serialized - matching the
~4.6 syncs per layer-visit measured. **One extra ~231 MiB staging buffer** would let `up`'s copy
overlap `gate`'s matmul, covering two thirds of the expert traffic. A second ~450 MiB buffer extends
it to `down`, and per-layer alternation needs both.

Note the buffers are sized per layer (231.2 vs 206.2 MiB across layers) because GSQ-RCO gives layers
different quant types.

### BUILT AND MEASURED 2026-12-03: the slab variant works and does not pay (+1.8%, noise)

Implemented `LLAMA_EXPERT_OVERLAP=1` (default off): a new optional backend iface triple
`upload_begin`/`upload_range`/`upload_end`, a dedicated CUDA upload stream
(`GGML_CUDA_MAX_STREAMS-1`), a staging slab with two events, and a scheduler change that skips the
full drain for host weights when that path is active (`ggml-backend.cpp`, gated on the same env var
so behaviour is byte-identical when off).

The mechanism is confirmed working: H2D moved to stream 6, kernels stayed on stream 4. Result:

| | t/s |
|---|---|
| baseline | 705.6 |
| built, overlap off | 704.6 (no regression, as required) |
| overlap on | 717.2 (**+1.8%, under the ~5% noise floor**) |

**Why it does not pay: `cudaMemcpyDeviceToDevice` is a kernel on ROCm.** The slab hands bytes to
`dst` with a D2D per uploaded range, and each expert tensor's upload is fragmented into **~69 ranges**
(the MoE cache holds scattered experts; the H2D only fills the gaps). Measured on the overlap run:
**193,003 `__amd_rocclr_copyBuffer` kernels, 1,707.6 ms** on the compute stream — ~160k kernels added
versus baseline, which at the §1 rate of ~3.6 us/kernel cancels almost exactly the H2D time hidden.
This is trap 2 of `00-STATE.md` (kernel count is the metric) walked into from a new direction.

Coalescing to one D2D per tensor is **not** available: the gaps between ranges are cache-provided
experts already written into `dst`, so a span copy would overwrite them with uninitialized slab bytes.

**Therefore the slab is the wrong design.** The next step is the original one: upload *directly into
`dst`* on the upload stream (no D2D at all, no added kernels) and get the buffer separation from
ggml-alloc instead, by giving the host-weight staging copies of `gate`/`up`/`down` distinct
allocations. Costs VRAM (~3 rotating buffers of the largest tensor, ~1.35 GiB, versus 450 MiB for the
slab) and touches `tensor_copy` allocation at `ggml-backend.cpp:1702`, where `ggml_set_input` +
`ggml_set_output` are applied only when `n_copies > 1` — those flags are exactly what stops galloc
recycling the region, and their absence is the real reason the buffers alias.

### Two other things ruled out the same day

- **`LLAMA_EXPERT_UPLOAD_ALL=N`** (skip the `ids` readback at >= N rows and upload every expert,
  removing the per-layer blocking `ggml_backend_synchronize`): **662.3 t/s, -6.1%** at N=512. The
  combinatorial argument that a large ubatch selects every expert is wrong *in practice* because
  `--ctx-checkpoints 32` fragments the prompt into chunks as small as 47 tokens, which genuinely
  select only a fraction of the 512 experts. At N=4000 (large chunks only, where the extra traffic is
  ~nil) it is **700.2 t/s vs 705.6 baseline** — so removing the per-layer drain buys *nothing
  measurable*, and the 21% idle is not the `ids` readback. The flag is left in, default off.
- **The router dependency caps overlap at within-layer.** Layer N+1's uploads cannot be issued during
  layer N's compute, because which experts to upload is known only after layer N+1's router runs,
  which is after layer N's FFN. Cross-layer prefetch is structurally unavailable without predicting
  the selection (what Strata's expert profiling does).

### The ceiling, and why prefill is not an overlap problem

Measured on the 24,516-token cold prefill (`ub8192-tiled`): window 33,443 ms = kernels 15,956 ms
(47.7%) + expert H2D 10,188 ms (30.5%) + idle 7,299 ms (21.8%), all on one stream.

Perfect overlap gives `max(compute, copy)` = 15,956 ms, i.e. wall 33,443 -> ~23,255 ms, **1.44x** —
and that is the ceiling with *zero* expert traffic, not just with perfect overlap. But 24,516 tokens
at Strata's ~1,900 t/s is **~12,900 ms**, which is *less than our compute time alone*. So the 3.1x
gap cannot be closed by overlap, prefetch, or buffering at all: **our kernels are the binding
constraint.** Where the compute goes:

| kernel | ms | calls |
|---|---|---|
| `mul_mat_q` (expert FFN, IQ3_XXS via MMQ) | 5,671 | 3,951 |
| `flash_attn_ext_f16<256,256,16,4>` | 2,543 | 120 |
| `mm_ids_helper<10>` | 856 | 1,407 |
| `gated_delta_net_cuda` | 749 | 396 |
| rocBLAS `Cijk_*` | 1,141 | 1,197 |
| `dsv4_hc_pre/post_f32` | 957 | 2,072 |
| `convert_unary_cont_vec4<float,bf16>` | 513 | 3,830 |

**Correction (same day, after doing the FLOP arithmetic):** the line above is right that compute sets
a floor, but the conclusion drawn from it here first — "the remaining ~2.3x is in the kernels" — was
wrong. The expert FFN is 2x(2560x640) + 2x(640x2560) = 9.83 MFLOP/expert/token/layer, x10 experts x48
layers = 4.72 GFLOP/token, x24,516 tokens = **115.7 TFLOP**. `mul_mat_q` does it in 5,671 ms =
**~20.4 TFLOPS**, already near the 7900 XT's ~25.7 TFLOPS fp32 vector peak; the headroom is the int8
matrix cores, perhaps 1.5-2x, and it is expensive kernel work. Strata's entire 12,900 ms covers the
same 115.7 TFLOP, so its sustained rate is comparable and its compute is **not** dramatically better.

**The gap is passes over the expert set.** Strata's 32768 prefill chunk makes a 24.5k prompt one pass
(~28 GiB / 23 GB/s ~ 1.2 s of H2D). We fragment into ~11 chunks and re-upload the whole expert set per
chunk *regardless of chunk size* — one chunk measured 47 tokens. Predicted wall with one chunk ~25 s
~ 980 t/s, corroborated by the measured **ub 6144 / ckpt 0 = 1005.7 t/s** vs **ub 2048 / ckpt 32 =
654.6** (1.54x).

So the next step is the deferred checkpoint break (keep checkpoints, defer the user-start batch break
until the batch holds a reasonable fraction of `n_ubatch`), *not* kernel work and not the upload path.
`--ctx-checkpoints 0` is not an acceptable shortcut: 0% prompt reuse, 55x on appends.

### BUILT AND MEASURED 2026-12-03: the checkpoint break fix, +24.9% cold at no reuse cost

> The first version of this section reported +12% from a single sample, and a later note dismissed the
> difference as noise against an apparent 5.5% spread. Both were wrong. Three repeat samples of one
> config land within **0.22%** (28,229.9 / 28,245.2 / 28,182.4 ms); the 31,276 ms reading that
> suggested 5.5% was a lone outlier, most likely a first-run-after-build effect, since two immediately
> following runs of that same config gave 29,546 and 29,555 ms. **Measure variance before calling
> anything noise.** Final figures below are means of repeat samples.


`tools/server/server-context.cpp`, the user-start break in the prompt-fill loop. Two independent break
sources fragment the prompt; this one was producing the tiny chunks. The min-step guard compares `pos`
against the last **created** checkpoint, and a break does not always create one, so two user messages
47 tokens apart can both break. Added: a mid-prompt break must also have filled a worthwhile fraction
of the batch.

The threshold is **position-dependent**, which turned out to matter more than its value. A wasted pass
over the experts costs the same wherever the chunk is, but a checkpoint's *value* is concentrated near
the end of the prompt, because a divergent edit is almost always to a recent message. Measured chunks
confirm it: the tiny chunks were early (567 tokens at position 2055, 818 at 7360). So the default is
`n_ubatch` through the bulk and `n_ubatch/8` spacing in the last `n_ubatch` tokens. `LLAMA_CKPT_BREAK_MIN`
sets the bulk threshold (0 restores the old behaviour), `LLAMA_CKPT_BREAK_TAIL` how far back the tail
reaches, `LLAMA_CKPT_BREAK_TAIL_MIN` the spacing inside it.

Measured on a 24,516-token conversation (`code-25k.json`), four axes via
`docs/qfn-perf/tools/prefix_reuse.py`:

| policy | chunks | cold | late-edit | late-edit reuse | append |
|---|---|---|---|---|---|
| old (`BREAK_MIN=0`) | 12 | 35,244 ms (699.6 t/s) | 6,326 ms | 83.1% | 2,312 ms (97.4%) |
| **default** (bulk `n_ubatch`, tail 8192/1024) | **7** | **28,219 ms (868.8)** | **6,319 ms** | **83.1%** | 2,308 ms (97.4%) |
| bulk `n_ubatch/2` (earlier default) | 8 | 29,550 ms (829.9) | 6,275 ms | 83.1% | 2,296 ms (97.4%) |
| tail spacing 2048 | 6 | 26,647 ms (920.0) | 10,981 ms | 74.9% | 2,290 ms (97.4%) |
| tail spacing 4096 | 5 | 25,489 ms (961.8) | 11,144 ms | 66.6% | 2,299 ms (97.4%) |
| tail reach 4096 | 6 | 26,586 ms (922.1) | 12,229 ms | 66.6% | 2,299 ms (97.4%) |
| **`BREAK_TAIL=0`** (opt-in) | **4** | **23,743 ms (1032.6)** | 9,530 ms | 66.6% | 2,301 ms (97.4%) |

**The default is Pareto-dominant over the old behaviour**: 12 -> 7 chunks, cold +24.9%, with late-edit
and append latency *and* reuse all unchanged. Nothing is given up for it.

**The Pareto frontier has only two points** - the default and `BREAK_TAIL=0`. Every intermediate tail
setting is dominated *on both axes at once*, which is the signature of a mis-modelled parameter rather
than a trade-off curve. The cause: the min-spacing rule places checkpoints **greedily left-to-right**,
so taking one early blocks a better one later. At spacing 2048 it took position 18379 and thereby
forfeited 20387, giving *worse* reuse than coarser spacing would have; at 4096 the next break was
forced to >= 20420, so 20387 was suppressed and reuse fell back to the 16324 checkpoint. Whether a
useful checkpoint is captured depends on accidental alignment between user-message offsets and the
spacing grid, so **there is nothing stable to tune here** - do not try to split the difference.

`BREAK_TAIL=0` is the cold-heavy option: 1.485x over the old behaviour (1032.6 t/s) for +3,204 ms on a
late edit. Appends are 97.4% at *every* setting, because the last user message always breaks
regardless of threshold - that invariant is what protects the common case.

Two notes on method, both of which nearly produced a wrong conclusion:

- **Cold prefill alone is not a valid score here.** The cheapest way to speed up a cold prefill is to
  stop checkpointing, which costs 55x on an append. Any change in this area must report all four
  axes, which is what `prefix_reuse.py` exists for.
- **An early-message edit barely probes checkpoint granularity** - almost nothing before it is
  reusable either way, so it showed 6.0% -> 0% and looked harmless. The *late* edit is the case that
  coarser checkpoints actually cost, and it showed 83.1% -> 66.6% on the flat threshold. The first
  version of this fix was measured only on the early edit and looked free.
- **Report reuse *latency*, not reuse percentage.** Tail spacing 2048 improved reuse over `BREAK_TAIL=0`
  (74.9% vs 66.6%) while being *slower* on the same edit (10,981 vs 9,530 ms), because it also added
  chunks. A policy can look better on the percentage and be worse for the user.
- **Chunk count is the trustworthy signal; t/s is corroboration.** Boundaries are deterministic and
  byte-identical across runs, and expert traffic is `n_chunks x expert_set x (1 - f)`. Timings needed
  repeat sampling to be usable at all.

Flat chunk rates make the mechanism visible: the 1488-token chunk ran at 471 t/s and the 4380-token
one at 998 t/s - identical expert traffic, more tokens to amortize it over.

Still fragmenting, not addressed: the `checkpoint_offsets` rule (breaks at `n_total - (4 + n_ubatch)`
and `n_total - 4`, `server-context.cpp:4520`) leaves 1286- and 627-token chunks at the tail. It exists
so a checkpoint can be created near the prompt end, which decode resumption needs, so it is
load-bearing; ~1900 tokens over 2 extra passes is the remaining headroom there.

### Why a bigger expert cache cannot fix this (2026-12-03)

Asked directly: why not keep the last used experts around? We do, and the server reports it:

```
ROCm0 MoE cache size = 5994.87 MiB for 40925.00 MiB of host experts
large batches: 43788 experts copied from the cache, 24198.54 MiB
```

The cache is **5.85 GiB against a 40 GiB expert set (14.6%)** and served **24.2 GiB** from VRAM during
this prefill, against ~190 GiB over PCIe — an 11% hit rate, i.e. almost exactly its share of the
expert set.

**Prefill has no temporal locality to cache.** With a large chunk every one of the 512 experts in each
of the 48 layers is selected, and each is used *exactly once per layer per chunk*. A cache holding a
fraction f of a working set that is 100% re-touched every pass returns f, and no replacement policy
changes that, because nothing is reused within a pass. Total traffic is

    n_chunks x expert_set x (1 - f)

Check: (24.2 + 190) / 40 GiB = **~5.3 passes**, which is the chunk count. The cache sets the constant;
**chunk count is the multiplier.**

This explains a result that had looked backwards: **a bigger cache measures worse** — 11000 MiB gives
724.8 t/s vs 2000 MiB at 760.4 t/s (fixed ub 4096). Cache size buys hit rate *linearly* but costs
VRAM that shrinks the ubatch, which *multiplies* chunk count. The multiplier wins.

**Corollary — this is why Strata borrows the expert cache for prefill.** During prefill the cache is
near dead weight, so its VRAM is worth more as chunk size. `generate.cpp:1000` borrows the top
expert-cache slots for prompt buffers via `Prefill::relayout` and refills them afterwards
(`pf_borrow = !o.no_prefill_borrow && !o.expert_profile.empty()`). That is not an add-on optimization;
it falls straight out of the arithmetic above. Porting it is the natural follow-up to the chunk fix.

**Do not re-propose "cache more experts" for prefill.** It is the one intervention in this area that
provably cannot work, because the prefill working set is the whole model.

### Design note: why the prefetch is tractable, and what it costs

Overlapping means uploading layer N+1's experts while layer N computes. In general that is impossible
- layer N+1's expert selection depends on layer N's output. **At prefill it is free**, because the
prediction is trivially "all of them": 8192 tokens x top-8 = 65,536 draws over 512 experts, so the
chance an expert goes unselected is ~e^-128. Every expert is used, with certainty, so there are no
ids to wait for and `st.used[]` can be skipped entirely above some token threshold.

Sketch, in `llama_context::sched_copy_experts` (`src/llama-context.cpp:3405`):

- above a token threshold (~1024, where "all experts used" becomes certain), ignore `st.used` and the
  cache, and issue **one** H2D copy of the layer's whole expert block per expert tensor;
- issue it on a second stream one layer ahead, and have the consuming `MUL_MAT_ID` wait on an event
  rather than on the compute stream;
- that needs **two** expert-block buffers to alternate (the block is 512 x ~1.665 MiB = **~851 MiB**,
  independent of ubatch), so about +851 MiB. At `-ub 8192` / cache 2000 the run sits at 11,543 MiB of
  20,480, so there is room - and the cache can pay for it, being irrelevant here (see above).

The second-stream machinery already exists: `devices[id].upload` is a separate backend on its own
stream (`llama-moe-cache.cpp:622`, *"its own stream, so they overlap the graphs"*), used today only
for between-graph swaps. The prefill uploads are issued on the compute backend instead
(`llama-context.cpp:3424`).

Expected: copies (10.3 s at `-ub 8192`) hide behind compute (16.9 s) -> ~16.9 s for 22,962 tokens =
**~1,359 t/s**, from 805. The one-whole-block copy also removes the fragmentation that currently
splits each layer into ~250 runs per expert tensor.

### What to fix, in value order (WRITTEN BEFORE THE CORRECTIONS ABOVE — items 1 and 3 are void)

1. **Coalesce the uploads.** One copy per layer instead of 363 attacks all three problems at once:
   bandwidth (→ ~27 GB/s), the ~49 µs inter-copy gaps, and the sync count. 7,996 → ~3,700 ms, plus
   most of the 5,434 ms of idle (≈79,000 of the gaps are one per copy).
2. **Overlap with compute** — double-buffer a layer's upload against the previous layer's matmul, as
   this doc originally proposed. With (1) done, ~3,700 ms hides behind 6,063 ms of compute.
3. **Extend 01's device-side lookup to the prefill path**, which removes the round trips rather than
   just the stalls.

Estimate: 19.5 s → ~6.5–8 s, i.e. **~480 → ~1,200–1,440 t/s** against Strata's 1,690–1,950. That is
~1.2–1.35×, the same ballpark decode is now in, so **prefill parity is viable.** Strata closes the
remainder with `--prefill auto` (cache-slot borrowing) and `--kv-resident` KV streaming, i.e. by also
moving fewer bytes — not yet analysed here.

Generic: every one of the three fixes helps any CPU-offloaded MoE model in llama, not just QFN.

## Prefill: ~3× slower than Strata (original diagnosis, 2026-11-25)

| | pe on p50 (68K) |
|---|---|
| llama | 570–590 t/s |
| Strata | 1,690–1,950 t/s |

Not profiled. Most likely causes:

- **Large batches bypass the cache:** for a 2048-token ubatch, nearly every expert is selected, so llama uploads each
  layer's experts per ubatch, without overlapping that with the previous layer's compute.
- **Strata's prefill path** borrows cache slots and streams expert weights so that uploading and compute overlap
  (`--prefill auto`, KV streaming with `--kv-resident`).

A larger `-ub` amortizes uploads better but costs VRAM (4096 OOM'd next to the cache and the drafter). Double
buffering the layer's expert upload against the previous layer's matmul is the generic fix, and it would help any
CPU-offloaded MoE model in llama, not just QFN.

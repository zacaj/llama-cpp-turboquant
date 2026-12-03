# 01 — MoE cache: a host round trip per MoE layer

> **Status (hindsight, 2026-12-02): LANDED, and it was the single biggest win of this whole effort.**
> The device-side lookup described under "Possible fix" was built. It took llama from 23.3 to
> 40.5 tok/s without drafting, roughly what this doc predicted (~41 → ~30 ms/token). Every number
> *below* is the pre-fix state and is kept only as the diagnosis. For current figures see
> [00-STATE](00-STATE.md).

**Cost:** ~9 ms/token of GPU idle time (llama 9.3 vs Strata 0.4 ms/token, single-token decode). Largest single gap.

## What happens

`--moe-cache-mib` (src/llama-moe-cache.cpp) decides cache hits and misses **on the host** at every MoE layer:

1. The scheduler starts a new split at the cache lookup, because it reads a host weight.
2. The split callback reads the layer's selected expert ids back from the GPU and **blocks**
   (`ggml_backend_tensor_get_async` + `ggml_backend_synchronize`, src/llama-moe-cache.cpp:805-806).
3. The LRU plans fills, the missing experts are uploaded (`ggml_backend_tensor_set_async`), and the slot map is
   copied to the device.
4. The GPU resumes with the next split.

So every MoE layer drains the GPU queue. The CPU has to wake up, plan, and refill it before the GPU does more work.

## Evidence

| per token | llama | Strata |
|---|---|---|
| `hipStreamSynchronize` calls | ~133 | ~2 |
| GPU gaps 10 µs – 5 ms | ~180, 9.3 ms | ~8, 0.4 ms |
| main thread time outside HIP calls | 1.3 ms | (n/a: Strata hosts the work elsewhere) |
| graph splits in the decode graph | 50 | 1 graph (~2 graph launches/token) |

The host's own planning work is small (llama's main thread spends ~1.3 ms/token outside HIP calls). The cost is the
idle GPU while the queue drains and refills, about 50 µs per round trip.

The MoE cache's *algorithm* is not the problem: hit rates are comparable (llama 89% at a 9280 MiB cache in the tuner,
Strata 85–93%).

## How Strata avoids it

The trace shows no per-layer stream syncs. CPU-side expert work and the GPU communicate through mapped (host-visible)
memory and small device kernels: `copy_rows_from_mapped_kernel`, `copy_i32_from_mapped_kernel` and
`doorbell_publish_res_kernel`, each ~49 per token, so about one per MoE layer. Hits are decided on the device, and the
GPU never waits for a host-side stream sync in the middle of the forward pass.

## Possible fix (not started)

Make the lookup GPU-side:

- Keep the expert → slot map resident on the device, and give the MoE matmul a per-expert pointer table
  (VRAM bank slot for a hit, pinned host memory for a miss).
- A missing expert is read directly from pinned host memory over PCIe. That costs about what uploading it does now,
  without the stall.
- Read the selected ids back asynchronously after the step (an event, not a stream sync), and update the LRU and
  upload new experts between steps, like Strata's `--adapt-every` loop.

Side effect: with no mid-graph host dependency, the whole decode graph becomes one GPU split. HIP graph capture then
covers it naturally, which also simplifies [04](04-spec-verify-breaks-graphs.md).

**Expected gain:** ~9 ms of round trips plus most of the ~1.7 ms of non-overlapped uploads
([05](05-expert-uploads-and-prefill.md)): ~41 → ~30 ms/token, about 24 → 32 t/s without drafting.

**Size:** large. It touches the MUL_MAT_ID kernels (pointer table instead of one contiguous weight tensor), the
scheduler split logic, and the cache's planning. A zero-copy read from host memory inside mmvq on RDNA3 is plausible
but unmeasured here.

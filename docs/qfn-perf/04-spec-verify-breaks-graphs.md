# 04 — Speculative verify batches lose HIP graph capture

> **Status (hindsight, 2026-12-02): RESOLVED.** Capture is healthy now —
> `hipGraphInstantiate` is **0 per round** ([doc 10](10-device-resident-round.md)), and the ~13.6
> `hipGraphLaunch` per round produce ~2,500 kernels, so the verify really is graph-captured. Fixed by
> [01](01-moe-cache-host-roundtrips.md) collapsing the 50-split decode graph (as this doc predicted
> under "Relationship to 01") plus the per-width graph slots of
> [07](07-spec-round-structure.md) (`0b0dc26b9`). Doc 07's separate ~0.9 ms/round of re-capture when
> the KV view grew is also gone.
>
> The numbers below are the pre-fix state. Note the lesson that survived: graph capture was never
> the bottleneck it looked like — the dead time is *inside* the graph, per dispatch ([11](11-kernel-dispatch.md)).

**Cost:** not isolated; it shows up as launch overhead with MTP drafting on. Only matters with drafting.

## Observation

Same 150-token decode, profiled:

| | `hipLaunchKernel` | `hipGraphLaunch` | `hipGraphInstantiate` |
|---|---|---|---|
| llama, **no drafting** | 3,285 | 7,348 (~49/token, one per split) | 47 |
| llama, **MTP** (verify batches of up to 5 tokens) | 175,915 | 1,762 | 294 |

Without drafting, llama captures each GPU split as a HIP graph. With MTP, the main model's splits run kernel by
kernel. The graph launches that remain are probably mostly the all-GPU MTP drafter, and graphs are re-instantiated
constantly.

GPU busy time in the MTP run was only ~46% of wall time (2,444 of 5,265 ms). The rest was round trips
([01](01-moe-cache-host-roundtrips.md)) and launch gaps.

## Likely causes (unverified)

- **Shape changes:** the verify batch size varies with how many drafts were proposed and accepted. Each new size
  changes node properties, so `ggml_cuda_graph_update_required` resets warmup or forces a re-capture
  (ggml-cuda.cu ~5606).
- **MUL_MAT_ID compatibility:** `ggml_cuda_graph_check_compability` disables graphs when a MUL_MAT_ID node
  `ggml_cuda_mul_mat_id_needs_sync` (ggml-cuda.cu ~3313, [TAG_MUL_MAT_ID_CUDA_GRAPHS]). Whether ncols 2–5 with these
  quant types hits the sync fallback was not checked.

## Diagnosing

`GGML_CUDA_GRAPH_DEBUG=1` enables the graph-decision logs, but they are `GGML_LOG_DEBUG`, and llama-server did not
print them even at `-lv 5`. Some ggml debug output is filtered before it reaches the common logger. Use temporary
`fprintf(stderr, …)` instrumentation in `ggml_backend_cuda_graph_compute` instead.

## Relationship to 01

If the MoE cache lookup moves to the GPU ([01](01-moe-cache-host-roundtrips.md)), the decode graph becomes one split.
Capture then reduces to "one graph per verify-batch size", which is a much smaller problem (few distinct sizes). Fix 01
first; graph work on today's 50-split layout would mostly be obsolete afterwards.

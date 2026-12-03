# 02 — Kernel count and op fusion

> **Status (hindsight, 2026-12-02): AUTHORITATIVE for the cost model. Read this before estimating
> anything.** The line *"the gap per kernel is 3.5–3.7 µs in every model, so each kernel removed
> saves about 3.6 µs plus its own runtime"* (below) is the measured constant this whole effort runs
> on, taken across four models. [Doc 11](11-kernel-dispatch.md) later built a *depth*-based cost
> model without checking this file, got answers 2.5× and 2× too large, and then "corrected" itself
> back to this number. **Kernel count is the metric; depth is not a cost model.**
>
> Also still-standing from here: Strata **was** profiled (1,990 kernels/token vs llama's 3,230), and
> the `quantize_q8_1 == mmvq` count identity. The "quantize sharing" idea it names was later
> implemented as `LLAMA_Q8_1_PRODUCER_ROWS` (landed, 248 → 163/verify).

**Cost:** ~4.3 ms/token of extra GPU gaps (llama 11.7 vs Strata 7.4 ms/token in gaps < 10 µs), plus some kernel time.

## The mechanism

On this GPU, back-to-back kernels leave **~3.7 µs** of idle time between them, even inside a HIP graph. Both engines
show it. So the cost of the gaps scales with how many kernels run:

| | kernels / token | tiny-gap ms / token |
|---|---|---|
| llama (single-token decode, HIP graphs active) | ~3,230 | 11.7 |
| Strata | ~1,990 | 7.4 |

This is a property of AMD/RDNA3. On NVIDIA, graph-launched kernels sit much closer together, so the same fusion work
would pay off less there.

## llama's kernels per token (no drafting)

| kernels / token | µs / token | kernel | generic? |
|---|---|---|---|
| 483 | 5,188 | `mul_mat_vec_f` (BF16/F32) | QFN-driven: many small unquantized projections, see [03](03-bf16-matvec.md) |
| 428 | 591 | `quantize_q8_1` | **generic**: one before nearly every quantized matvec |
| 427 | 7,596 | `mul_mat_vec_q` | the real work |
| 256 | 502 | `rms_norm_f32` | generic op, but the count is high from the 4-stream hyper-connections |
| 187 | 218 | `unary_op_kernel` | generic op |
| 185 | 320 | `k_bin_bcast` | generic op |
| 164 | 309 | `unary_gated_op_kernel` | generic op |
| 125 | 405 | `__amd_rocclr_copyBuffer` | MoE-cache slot-map / expert uploads, see [01](01-moe-cache-host-roundtrips.md) |
| 113 | 133 | `scale_f32` | generic op |
| 96 + 96 | 389 | `dsv4_hc_pre_f32` / `dsv4_hc_post_f32` | **QFN-specific** (DeepSeek-V4-style hyper-connections) |
| 88 + 36 + 24 | 527 | `k_get_rows*` | mixed |
| 53 / 49 | | `cpy_scalar` / `concat_cont` | generic op |
| 48 each | | `topk_moe_cuda` (already fused), `moe_weighted_reduction`, `set_rows` q8_0, `rope_multi`, `fwht_cuda` | mixed |
| 36 each | | `ssm_conv_f32`, `gated_delta_net_cuda`, `fill_kernel` | **QFN-specific** (GDN layers) |
| 12 each | | `lightning_indexer_kernel_vec`, `argsort`, `top_k_mask` | **QFN-specific** (indexer / kpool) |

Strata's equivalents include fused kernels like `native_gu_fused_kernel<…>` (gate+up per expert type) and
`native_down_lds_kernel`.

## Generic vs model-specific

ggml fuses by matching op sequences (`ggml_cuda_can_fuse` and friends in ggml-cuda.cu: rms_norm+mul, routed/shared
gate+up matvec, top-k MoE, …). A new pattern helps every model whose graph emits that sequence.

- **Generic, helps other models (mostly on AMD):**
  - `quantize_q8_1` sharing: when one activation feeds several quantized matmuls (Q/K/V, GDN's input projections),
    quantize it once, or fold the quantize into the preceding norm. Not yet checked how many of the 428 share an
    input here.
  - Longer elementwise chains: norm → scale → mul → add, unary/gated activations, cpy/concat.
- **QFN-specific (also DeepSeek-V4-style relatives):** hyper-connection pre/post plus their norms, the
  indexer/kpool path.
- **Shared with the hybrid GDN family, not QFN-only:** the GDN path (`ssm_conv`, `gated_delta_net`, `fwht`) also
  runs in Qwen3.6-35B-A3B, Qwen3.8-27B and Inkling-2-Mini (measured 2026-11-25, see the cross-model table below).

Rough guess, from op names only: a third to a half of the ~1,240 extra kernels could go with generic patterns.
A typical dense model at batch 1 launches far fewer kernels per token, so it would gain proportionally less.

## Quant independence

The kernel list comes from the architecture, not the quant: IQ3, Q4_K or TQP produce the same ~3,200 kernels. Only
the `mul_mat_vec_q` instantiation and its time change. Quant mixes that leave more tensors unquantized shift kernels
from `mul_mat_vec_q` + `quantize_q8_1` to `mul_mat_vec_f`, without changing the total much.

## Cross-model comparison (2026-11-25)

Same method (llama, single-token decode, drafting off, 150 tokens, rocprofv3). The other three models run fully in
VRAM, at 8K context, with one slot and each model's usual mcfg flags.

| kernels / token | QFN | Qwen3.6-35B-A3B TQP-2.89bpw | Inkling-2-Mini UD-IQ3_XXS | Qwen3.8-27B IQ3_XXS |
|---|---|---|---|---|
| elementwise / copy / rows | 987 | 485 | 4,197 | 499 |
| `quantize_q8_1` | 428 | 292 | 385 | 384 |
| quantized matvec (mmvq) | 428 | 292 | 385 | 384 |
| BF16/F32 matvec (mmvf) | 483 | 140 | 592 | 96 |
| norms | 256 | 191 | 514 | 305 |
| GDN / linear attention | 132 | 180 | 384 | 160 |
| MoE routing / top-k | 120 | 80 | 96 | — |
| hyper-connections | 192 | — | — | — |
| runtime copies | 141 | 7 | 214 | 6 |
| **total** | 3,231 | 1,717 | 7,560 | 1,915 |
| wall ms / token | 41.4 | 16.1 | 50.8 | 33.6 |
| gaps < 10 µs, ms / token | 11.7 | 6.2 | 26.4 | 7.1 |
| gaps as share of wall | 28% | 39% | 52% | 21% |

- The gap per kernel is 3.5–3.7 µs in every model, so each kernel removed saves about 3.6 µs plus its own runtime.
- `quantize_q8_1` equals the mmvq count exactly in all four: no activation is ever reused across matvecs today. That
  makes quantize sharing / folding the most universal target.
- About 90% of QFN's kernels have counterparts in the other three. Only the hyper-connections and the MoE-cache
  copies are QFN-only.
- Inkling-2-Mini's 24 layers run twice (a looped architecture), and it is extremely elementwise-heavy (1,567
  `k_bin_bcast`, 627 `scale_f32`, 547 `concat` per token). It also takes rocBLAS `gemv` (44/token), non-flash
  `soft_max` (120/token) and 214 `copyBuffer` per token. Those were not investigated.
- `fwht` counts per layer differ (A3B 3, the others ~1). It may come from KV-quant rotation rather than GDN; unverified.

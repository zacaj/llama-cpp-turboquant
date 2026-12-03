# 03 — BF16 matvec time

**Cost:** ~5.2 ms/token of kernel time in `mul_mat_vec_f` (483 kernels/token), single-token decode. This is the
biggest kernel family after the quantized matvecs (`mul_mat_vec_q`, 7.6 ms), and it accounts for more than the whole
llama–Strata kernel-time difference (3.2 ms).

**Status:** observed, not investigated.

> **Hindsight (2026-12-02): one of the two "Possible fixes" below is now refuted.**
> *"Fuse the small projections that share an input into one matvec (concatenate weights at load)"*
> was built and measured in [doc 11](11-kernel-dispatch.md): **−4.4% tok/s.** llama's matvecs
> already carry a fused elementwise consumer (`has_fusion`), and widening one forfeits that — ~1
> matvec saved buys ~3 elementwise kernels. llama already ships the machinery (`create_merged` in
> `src/models/qwen4exp.cpp`), so this needs no new code to retest; it just loses.
>
> Open question 3 is also answered: Strata *does* fuse these into neighbouring kernels, which is
> exactly why its multi-output GEMV wins where llama's weight merge loses.
>
> The **requantize-to-Q8_0** option below is untested and is the only live idea here.

## What's known

- The IQ3_XXS GGUF has **388 BF16 tensors** (plus 388 F32 and 1 F16), loaded with the rest of the non-expert weights
  into `ROCm0 model buffer = 3785 MiB`.
- Breakdown (no drafting, per token): `mul_mat_vec_f<bf16, float, 1, 256>` ~2.4 ms, `<bf16, …, 1, 160>` ~2.2 ms,
  `mul_mat_vec_f<float, float, 1, 256>` ~0.6 ms.
- With MTP drafting, the ncols = 2 and 3 variants appear too (verify batches).
- 483 kernels per token is ~10 per layer, so they are likely per-layer small projections (hyper-connection,
  GDN gates, indexer, router), not one big tensor.

## Open questions

1. Which tensors are they? List the BF16 tensors from the GGUF header (`tools/` has no reader yet; a numpy-free
   header parser was used ad hoc) and match them to the kernel shapes.
2. Is the time bandwidth-bound? Compare bytes read per call with the 7900 XT's ~800 GB/s. Small BF16 matrices may be
   dominated by launch/ramp time rather than bandwidth, which makes this partly [02](02-kernel-count-fusion.md).
3. What does Strata do with the same tensors? It reads the same GGUF. Its profile shows no separate BF16 matvec
   family, so it may fuse them into neighbouring kernels or convert them at load.

## Possible fixes

- Fuse the small projections that share an input into one matvec (concatenate weights at load).
- Requantize those tensors (e.g. Q8_0) to move them onto the faster `mul_mat_vec_q` path. That changes model
  quality slightly and would need checking against Strata's handling.

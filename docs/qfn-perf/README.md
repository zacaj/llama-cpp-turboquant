# Qwen3.8-Flash-Next (QFN) decode speed: llama.cpp vs Strata

> ## → Start at [00-STATE.md](00-STATE.md)
>
> That file is the authoritative reference: the one cost model, current numbers, the full ledger of
> what was tried and what happened, the open items ranked, and the measurement traps. **Read it
> before proposing, estimating or measuring anything here.** This README keeps the setup notes,
> the reproduction recipes and the original per-issue index.
>
> Each doc 01–11 now carries a hindsight status header. Three of the eleven landed; several have
> premises that later measurements refuted, and those are marked at the top of the doc rather than
> only in the index below.

Measured 2026-11-24/25 on the 7900 XT (20 GiB, RDNA3) + Core Ultra 265K + 128 GiB DDR5, model
`Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` (177B MoE: 512 experts, top-8, ~1.1 MiB per expert per layer),
with experts on the host and a VRAM expert cache in both engines.

## Headline numbers (2026-12-01, matched settings)

Both engines run 1 slot (`parallel 1`) at temp 0.8. Each prompt runs 3 times with 600 tokens generated; the table gives
bench.py median tok/s, with draft acceptance in parentheses. The prompts:
- `p50` is a 68K-token context, served from the prompt cache after the first run.
- `code` / `prose` are short no-thinking prompts.

| Engine / drafting | p50 | code | prose | VRAM used |
|---|---|---|---|---|
| **llama, no drafting** | **40.5** | 44.6 | 46.2 | 19.4 GiB |
| **Strata, no drafting** | **50.3** | 55.5 | 55.3 | 20.0 GiB |
| llama, MTP | 68.9 (0.85) | 75.6 (0.78) | 57.0 (0.47) | 19.7 GiB |
| Strata, MTP | 95.4 (0.87) | 97.0 (0.66) | 76.9 (0.53) | 20.1 GiB |
| Strata, DFlash2 | 88.9 (0.86) | 96.5 (0.74) | 73.9 (0.73) | 20.0 GiB |

Strata is **~1.2× faster without drafting** (2.1× at the 2026-11-25 baseline) and **~1.3–1.4× with MTP** (2.5× before).
Without drafting the gap is now mostly kernel time and launch gaps ([02](02-kernel-count-fusion.md),
[03](03-bf16-matvec.md)). With MTP the remaining gap is the round structure ([07](07-spec-round-structure.md)).

The runs:
- **llama:** `zac-stock` @ `de8397853` with the TEMP probes in the tree (all env-gated off, except the mmvq table edit).
  - MTP: `qfn-strata` as configured, with `--moe-cache-mib 11000`, `LLAMA_GDN_REPLAY=1` and `LLAMA_SPEC_ADAPT=0.33`.
  - No drafting: the `--spec-*` flags dropped and the cache raised to 12000 MiB.
- **Strata:** `terminal/strata-swift-iq3_xxs{-nospec,-mtp,}.json` with `parallel` 2 → 1 (expert cache `auto`, so it
  fills the card). It runs with ~0.4–0.7 GiB less free VRAM than llama, which is kept at 11000 for display headroom
  (`models.yaml`).
- **Reproduce:** `tandem-ports/bench/compare.sh` (log: `tandem-ports/bench/logs/compare.out`).

The 2026-11-25 baseline, for history: Strata no drafting 48.6, MTP 70–103, DFlash2 91–94; llama no drafting 23.3, MTP
~37 (p50, 68K, `-n 5`, 2000 tokens).

## Where llama's time goes (single token per step, rocprofv3, 150 decoded tokens)

> **Stale (pre-01).** This table is the 2026-11-24/25 state, before the MoE-cache fix removed the
> 9.3 ms/token row. It is kept because it is the only side-by-side kernel-time comparison with Strata
> we have, and two of its rows are still load-bearing: **llama's kernel time is only ~20% above
> Strata's** (18.4 vs 15.2 ms/token), and Strata runs ~1,990 kernels/token against llama's ~3,230.

| ms / token (profiled) | llama | Strata | Δ | Issue |
|---|---|---|---|---|
| GPU kernels running | 18.4 | 15.2 | 3.2 | [03](03-bf16-matvec.md), [02](02-kernel-count-fusion.md) |
| tiny GPU gaps between kernels (< 10 µs) | 11.7 | 7.4 | 4.3 | [02](02-kernel-count-fusion.md) |
| host round-trip GPU gaps (10 µs – 5 ms) | **9.3** | 0.4 | **8.9** | [01](01-moe-cache-host-roundtrips.md) |
| expert uploads not overlapped with compute | 1.9 | 0.25 | 1.7 | [05](05-expert-uploads-and-prefill.md) |
| **total** | **41.4** (24.7 t/s) | **23.3** (44.1 t/s) | 18.1 | |
| kernels / token | ~3,230 | ~1,990 | | |
| `hipStreamSynchronize` / token | ~133 | ~2 | | |

With MTP drafting on, llama's verify batches additionally lose HIP graph capture: [04](04-spec-verify-breaks-graphs.md).
With MTP drafting on, the round structure dominates: see [07](07-spec-round-structure.md).

## Issues, by size

1. [MoE cache: host round trip per MoE layer](01-moe-cache-host-roundtrips.md) — ~9 ms/token. Biggest single item; a design change.
2. [Kernel count / op fusion](02-kernel-count-fusion.md) — ~4.3 ms/token of gaps from ~1,240 extra kernels per token. Partly generic (helps other models, mostly on AMD), partly QFN-specific.
3. [BF16 matvec](03-bf16-matvec.md) — ~4.6–5.2 ms/token in `mul_mat_vec_f` on 388 BF16 tensors. Not investigated yet.
4. [Speculative verify batches break HIP graphs](04-spec-verify-breaks-graphs.md) — only matters with drafting on.
5. [Expert uploads and prefill](05-expert-uploads-and-prefill.md) — ~1.7 ms/token at decode; prefill is ~3× slower than Strata's.
6. [Split-window pipelining](06-split-window.md) — design for hiding CPU-miss expert time.
7. [Speculative round structure](07-spec-round-structure.md) — **the MTP-drafting gap**: draft and verify GPU time match Strata, but llama spends ~7–10 ms per round on host-driven handoffs vs Strata's ~0.3 ms. A structural difference (Strata runs a device-resident round); also documents ggml scheduler syncs found on the way.
8. [tandem.cpp vs this fork](08-tandem-comparison.md) — another llama.cpp patch set chasing Strata on QFN: measured slower here in both modes; feature map; ports 1–4 measured (no gain, not committed) and **GDN_REPLAY ported** (−480 MiB VRAM, same speed, fused into the GDN kernel); expert-cache size vs speed.
9. [gsched / host prologue](09-gsched.md) — the gsched executor idea (premise superseded: the decode graph is already 2 splits, the moe-cache already uses a doorbell); what the ~1.7 ms/token of pre-launch host time really is (moe `before_compute`, PLE page faults, synced input uploads); async inputs + resident PLE = +3.5%; Strata `--ple-io` ram vs direct.
10. [Device-resident MTP round (scoping)](10-device-resident-round.md) — llama's round today (~4.8 ms/round of GPU idle at phase boundaries, 2+n draft decodes with CPU sampling each) vs Strata's round graph + captured steps + mapped outputs; phased plan A–D (device draft chain, fused catch-up, GPU accept, one host wait); expected ~10–14% on MTP.
- [11 — Kernel dispatch, not host handoffs](11-kernel-dispatch.md) — phase A null result; the draft is at parity with Strata; 9.5 ms/round of GPU dead time from 2721 dispatches per verify
- [12 — MoE cache misses and VRAM](12-moe-cache-misses-and-vram.md) — **current**: the MTP stalls are CPU-computed expert-cache misses (~229 µs per doorbell); hit rate and slot-0 VRAM are the levers; borrow 512 + re-pool bound landed; Phase A re-tested null; head-to-head 55.8 vs 68.8 t/s

## Outlook

*(Written 2026-11-25. Since then (1), part of (2) and (4) landed; see the headline table for where things stand.)*

Fixing (1) alone should take llama from ~41 to ~30 ms/token (~32 t/s without drafting) against Strata's ~23 ms.
Reaching parity also needs (2) and (3). Each is its own project, so by the "only worth it if close to Strata" bar,
this was parked after the diagnosis. llama stays useful as a baseline.

Kernel quality is **not** the main story: llama's total kernel time is only ~20% above Strata's.

## Setup notes

- llama: `~/bin/llama.cpp` branch `zac-stock`, `build-rocm` (`GGML_HIP_GRAPHS=ON`), models.yaml profile `qfn-strata`
  (`--cpu-moe --moe-cache-mib 10500 --moe-cache-cpu-share 0`, `-ub 2048`, q8_0 KV, `--parallel 1`, 72K ctx,
  MTP drafter `mtp-Qwen3.8-Flash-Next-Q2_0-experts-frspec-65k.gguf`). The no-drafting runs dropped the `--spec-*`
  flags and raised the cache to 12000 MiB to use the freed VRAM (18.9 GiB in use vs Strata's 19.6 GiB).
- Strata: `terminal/strata-swift-iq3_xxs.json`. The no-drafting copy (`strata-swift-iq3_xxs-nospec.json`) sets
  `"drafting": "off"` plus `--spec 2 --suffix-draft 0 --lookup-max-t 0`. The native IQ pack refuses `--spec` < 2,
  so it verifies a 2-token window with nothing to draft from (`draft_n` = 0 confirmed).
- llama fixes this work depended on (uncommitted at the time of writing): qwen4exp MTP d2t loader + `fc_embd`/`fc_hidden`,
  kpool build guard for the dense MTP layer, hybrid-memory `seq_pos_min/max` ignoring an empty recurrent cache
  (lets the draft KV window evict), and `scripts/moe-cache-tune.py` free-VRAM parsing.

## Reproducing the profiles

```bash
# llama (args file = NUL-separated llama-server args)
xargs -0 -a ARGS rocprofv3 --hip-runtime-trace --kernel-trace --memory-copy-trace -f csv -d OUT -o run -- \
    build-rocm/bin/llama-server --host 127.0.0.1 --port 3019
python3 tools/decode_window.py 3019          # warm-up 100 tokens, then prints WINDOW <t0> <t1> for a 150-token decode
pkill -INT -x llama-server                   # SIGINT so rocprofv3 flushes
python3 tools/kernel_summary.py OUT T0 T1    # kernel time, top kernels, memcpy, HIP API counts
python3 tools/gpu_gaps.py OUT T0 T1          # GPU idle-gap histogram, per-thread API/sync time
python3 tools/kernels_by_stream.py OUT T0 T1 # main model vs drafter (separate queues)
```

Strata: run `serve/server.py --engine strata --config <cfg> --port 3019` under rocprofv3. The trace reaches the
engine child. SIGINT the **engine** process (child of server.py) first so it writes its CSVs, which land in
`OUT/<host>/<pid>_*.csv`; symlink them to `run_*.csv` for the tools.

Caveats: the profiler slows llama's MTP run noticeably (37 → 30 t/s) but barely changes the no-drafting runs
(23.3 → 24.7 is within run-to-run noise, Strata 48.6 → 44). The short story prompt has ~7 tokens of context. The
p50 bench numbers include 68K of attention context, the profiles do not.

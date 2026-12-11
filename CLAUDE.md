# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> **Read [AGENTS.md](AGENTS.md) before doing any work here.** It is now upstream's file (same content
> as ggml-org/llama.cpp's): AI-generated code is allowed with the user 100% responsible for every
> line, and forks are explicitly exempt from its PR rules. Still follow its conventions here: ask the
> user for confirmation before each of `git commit` / `git push` / `gh pr create` / issue actions,
> every single time; use an `Assisted-by:` trailer (not `Co-authored-by:`) in commit messages; keep
> ASCII punctuation. Those rules override generic instincts elsewhere in this file.

## What this is

The working branch is **`zac-stock`**: stock `ggml-org/llama.cpp` master, rebased onto upstream at
`e339c7d31` (2026-12-04), plus ~110 user commits of perf/tooling work -- MoE expert-cache management
(`--moe-cache-mib` and friends, `src/llama-moe-cache.cpp`), KV streaming (`--kv-stream` /
`--kv-resident-mib`), speculative/MTP draft-depth work (adaptive draft depth, per-position
acceptance), CUDA/HIP kernel fusions, request logging (`--req-log-dir`), and the `docs/qfn-perf/`
perf-investigation corpus.

The **TurboQuant+** lineage (Walsh-Hadamard-rotated polar-codebook quantization: `turbo2`/`turbo3`/
`turbo4` KV types, `TQ3_1S`/`TQ4_1S` weights) is now **dormant**: it lives on the `zac` branch and in
the separate `~/bin/llama-cpp-turboquant` checkout, based on `TheTom/llama-cpp-turboquant`
(`feature/turboquant-kv-cache`). The codec papers still live in the sibling repo
`TheTom/turboquant_plus` -- read the specific paper before changing turbo-type behavior, not just the
code. What survives on `zac-stock`:

- `GGML_TYPE_TURBO4_0` (=201, `ggml/include/ggml.h`) -- KV-cache-only, and *without* the turbo
  fork's internal WHT: per its ggml.h comment, rotation is done by llama's `attn_rot` instead.
  `turbo2`/`turbo3` and the `TQ*` weight types are gone from this branch.
- Hadamard folding support (load-time guards + MTP inverse-transform wiring -- see architecture
  notes below).

Remote/branch layout:
- `upstream` remote -> `ggml-org/llama.cpp` **directly** (an earlier version of this file claimed
  there was no direct remote; that is stale). `git fetch upstream` then
  `git rev-list --count HEAD..upstream/master` gives the behind count (184 as of 2026-12-10).
- `origin` -> `zacaj/llama-cpp-turboquant` -- a legacy name; it hosts both `zac` (dormant turbo
  line) and `zac-stock` (current work).
- `TheTom` -> `TheTom/llama-cpp-turboquant`.
- Branches: `zac-stock` (active), `zac` (dormant; its merge-base with `zac-stock` is the old
  `15586e2d7`, so the two lines are largely separate), `master` (upstream snapshot at the rebase point),
  `backup/zac-stock-pre-rebase-2026-12-04`, and unmerged experiment branches `qwen4`,
  `zac-stock-ema`, `zac-stock-tps`.
- Worktrees: `~/bin/llama.cpp-gsched` (`gsched`), `~/bin/llama.cpp-wt` (`tandem-ports`).

## Two machines: native ROCm on the desktop, CUDA docker on the NAS

- **Desktop (this machine, RDNA3 -- 7900 XT / gfx1100):** native builds in `build-rocm/` with
  `GGML_HIP=ON`, `GGML_HIP_GRAPHS=ON`, `GGML_HIP_RCCL=OFF`; ROCm 10.2 lives under
  `~/opt/rocm-10.2.0` (its `lib/llvm/bin/clang` is the HIP compiler -- `build-rocm/CMakeCache.txt`
  is ground truth for the exact invocation). Run `build-rocm/bin/llama-server` directly; profiling
  goes through `rocprofv3` plus the analysis scripts in `docs/qfn-perf/tools/` (recipes in
  `docs/qfn-perf/README.md`).
- **NAS (CUDA):** the `llama-cpp` docker-compose service (compose project `llama-stock`, image
  `llama-stock:dev`, built from `.devops/cuda.Dockerfile` with `CUDA_DOCKER_ARCH=120a`). The
  compose file's `/mnt/llm` + `/mnt/2508` mounts and its shared `data/logs` with the turbo checkout
  only exist on that machine -- none of those paths are present on the desktop.
- The `scripts/*.sh` wrappers shell into the docker image, so they belong to the CUDA/NAS side; the
  desktop's native build tree is not a substitute for them.

Stale-by-design leftovers in `docker-compose.yml` (turbo era, ported over with the tooling): the
`TURBO_AUTO_ASYMMETRIC` / `GGML_TQ_NATIVE` env vars are read by no code in this tree, and the
`-ctk`/`-ctv` quick-reference table still lists `turbo2`/`turbo3` rows for types that don't exist
here. Its one surviving policy comment is still worth honoring: **V tolerates aggressive compression,
K does not** -- keep `-ctk` at f16/q8_0 and push compression onto `-ctv`.

## Build

Desktop/ROCm (the day-to-day path here): configure and build into `build-rocm/` with the flags
above; see `docs/build.md` and CMakePresets.json for the general/upstream flow. NAS/CUDA:
`docker compose build llama-cpp`.

## Test

- `ctest` from the build tree (`build-rocm/` on the desktop; inside the container on the NAS) runs
  the suite under `tests/` (chat parsers, GGUF I/O, backend ops, grammar, tokenizer, etc). Run a
  single test with `ctest -R <name>` or invoke the compiled `tests/test-*` binary directly.
- `ci/run.sh <results-dir> <mnt-dir>` runs the full upstream CI matrix (`GG_BUILD_CUDA=1`,
  `GG_BUILD_VULKAN=1`, etc. env vars select backends).
- Perplexity/quality regression checks against real models go through `scripts/perplexity-run.sh`
  and the imatrix scripts below, not CTest -- those need real GGUFs and a GPU, so they're driven
  through the docker image (CUDA side).

## docker-compose (CUDA/NAS side)

`docker-compose.yml` defines how the CUDA machine runs this day to day:

- **`llama-cpp`** -- the real service. Its `command:` block is normally left commented-out except
  for one active config; when changing server flags, edit that block rather than passing flags
  externally. The `-ctk`/`-ctv` comment table above it is turbo-era (see the stale-leftovers note) --
  there is no README compression-ladder section to keep it in sync with anymore.
- **`prompt-logger`** (port 3002) and **`prompt-router`** (port 3003) -- thin Python reverse
  proxies in front of `llama-cpp`'s port 8080. `prompt-logger` records every request/response to
  `data/logs/prompts/` (used later by `dedup-prompt-logs.py` / `extract_prompt_corpus.py` to
  build calibration corpora from real traffic); `prompt-router` is the same proxy with logging
  off, for routing without the disk cost. Direct access to `llama-cpp` on 8080 bypasses both.
- Models are expected under `/mnt/llm/llama.cpp/models` (mounted `/models`), with a secondary
  `/models2` mount for overflow storage -- most scripts below default to searching both, in that
  order. (NAS paths only.)
- `scripts/fit-print.sh` previews the memory-fit decisions (`llama_params_fit`) for the
  `llama-cpp` service's *current* `docker-compose.yml` command, without loading model weights --
  reads flags via `docker compose config`, so it never goes stale relative to the compose file.

## Fork-specific tooling (scripts/)

Beyond upstream's `scripts/`, this repo carries a GGUF/quantization/corpus toolchain ported from the
`zac` branch. Common conventions across these: bash wrapper scripts run the heavy lifting inside the
`llama-cpp` docker image (so no local Python/gguf-py install is needed) and take a bare filename
that's resolved against `MODELS_DIR`/`CORPUS_DIR`/`IMATRIX_DIR` env vars (defaulting to the models
mount) rather than requiring absolute paths.

For any general-purpose operation (not a true one-off), add a script under `scripts/` following
this pattern rather than running the equivalent as an ad hoc shell/docker command. It should be
reusable the next time the same kind of task comes up, documented with a header comment like the
existing scripts (purpose, usage, path-resolution rules), and go through Docker per the rule
above rather than assuming host tooling.

**Script design patterns:** New and refactored scripts should follow these conventions where
applicable: (1) use a `resolve_path()` helper that maps common directories (MODELS_DIR, DUMP_DIR)
to container paths and mounts alternate absolute paths verbatim; (2) deduplicate docker mounts
using an associative array keyed by host path to avoid double-mounting; (3) support optional
arguments for output location, with auto-generated filenames when output is a directory; (4)
create parent directories as needed rather than requiring pre-existing structure. See
`gguf-layer-quants.sh` for a recent example.

**Documentation:** When adding a new script, add a one-line entry to the list below with its
purpose and usage. Update this list if you significantly change a script's interface.

- `imatrix-gen.sh`, `imatrix-combine.sh` -- generate/merge importance matrices from a text corpus
  for a model; combine is token-count-weighted, not a naive average.
- `perplexity-run.sh` -- run `llama-perplexity` against a corpus, print final PPL.
- `ppl-context-curve.sh` + `merge_context_curve.py` -- measure how much a model actually gains from
  distant context, per position. Runs each segment twice (a deep arm at full context with
  `--ppl-first 0 --chunks 1`, and a shallow arm at small `-c` with `--ppl-stride`), then subtracts
  their per-token NLL. Both arms score identical tokens, so content difficulty cancels and the
  remaining gap is attributable to context depth -- the deep arm's own curve is *not* usable alone,
  since later parts of a session are more repetitive and that moves NLL more than depth does. The
  gap should be ~0 at the earliest joined positions (where the shallow window still covers
  everything), which is a free per-run correctness check. Stats are clustered by segment, not
  token, since tokens within a session are correlated.
- `tag_token_blocks.py` -- label every token of a session segment with the block it came from
  (`assistant/thinking`, `user/tool_result`, ...), so `merge_context_curve.py --kinds assistant/`
  can restrict to tokens the model actually generates. This is not optional for interpreting a
  curve: `tool_result` alone is ~56% of tokens and is the only kind with a *negative* context gain
  below 57k, so it inverts the pooled mean. Input tokens are prefilled at inference and the model's
  loss on them is never exercised, so they belong in the by-kind table as a control, not the
  headline. Alignment is guarded twice (tokenizer pieces must reconstruct the text byte-for-byte,
  and token ids must match the perplexity run's own); a segment failing either is skipped rather
  than mislabeled.
- `extract_session_corpus.py` -- convert Claude Code `.jsonl` session logs into prompt-logger-shaped
  JSON (plus `--text-dir` for plain-text renders). The jsonl is a uuid *tree*, not a log: resume
  replays records verbatim and rewind forks history, so it dedupes by uuid and walks root-to-leaf,
  emitting one segment per root. Do not size or select segments by `compactMetadata.preTokens` --
  measured against real token counts it ranges 0.34-11.62x.
- `tokenize_prompt_logs.py` -- real token counts for prompt-log JSON from either corpus (proxy logs
  or session segments), via `llama-tokenize` in the container. `prompt_chars` is a poor size proxy
  (chars/token ranges 1.41-4.01), so a char threshold cannot select "segments over 100k tokens".
- `corpus-holdout-slice.sh` -- cut an untouched tail slice out of a corpus already consumed (by
  `--chunks N`) for imatrix generation, for a no-overlap PPL eval set.
- `corpus-token-sample.sh` - cut a byte prefix from a corpus sized to land near a target token
  count, measured via a real tokenizer rather than a fixed bytes-per-token guess.
- `perplexity-sweep.sh` - run `llama-perplexity` across the cartesian product of one or more
  models, one or more `expert_used_count` (k) overrides, and one or more corpora, keeping the full
  per-chunk log per combination and writing a summary table (TSV + markdown).
  `perplexity-quant-sweep.sh` is a thin wrapper over it for the common single-corpus, no-k-sweep
  case (`<corpus-file> <model...>` positional interface).
- `quantize-iq4xs-uniform.sh` -- requantize to a uniform IQ4_XS (forces attn_qkv/ffn_down/attn_v to
  iq4_xs instead of llama.cpp's default q5_K bumps) for a smaller file at a measured quality cost.
- `gguf-layer-quants.sh` / `gguf_layer_quants.py` -- dump a GGUF's per-tensor type/shape/size as
  TSV, for auditing quant mix after a custom quantize.
- `prune_moe_experts.py` + `lowest_experts_from_profile.py` -- remove specific experts from MoE
  GGUFs directly on quantized tensors (no dequant round-trip); the latter turns a per-layer expert
  activation profile into the CSV the former expects. All layers must drop the same expert count.
- `moe-expert-profile.sh` + `merge_moe_profiles.py` -- generate that per-layer expert activation
  profile from one or more perplexity-style text corpora (no live traffic needed), via the
  `llama-moe-weights` example's `-o` flag; merges multiple corpus runs into one summary CSV. Also
  writes a sibling `.weighted.csv` (summed router weight-mass per expert, not just selection
  count) -- prefer this as `lowest_experts_from_profile.py`'s input over the plain count CSV.
  Measured on Qwen3.6-35B-A3B at 40% expert removal: weight-mass-based pruning beat count-based
  on PPL across every corpus and `expert_used_count` tested (-2% to -15%, gap widens at higher k)
  since raw-count pruning can discard experts that are rarely selected but dominant (high-weight,
  rank-1) whenever they are.
- `moe-cache-tune.py` -- picks `--moe-cache-mib` / `--moe-cache-cpu-share` for a llama-server
  command (see `docs/moe-cache.md`): runs the server at 2 cache sizes x 3 CPU shares, fits the
  time per token, and replays the recorded routing through a copy of the cache logic
  (`src/llama-moe-cache.cpp`).
- `dedup-prompt-logs.py` / `extract_prompt_corpus.py` -- turn `prompt-logger`'s JSON dumps into a
  deduplicated plaintext calibration corpus (whole-file dedup, then leaf-string dedup, since
  real traffic replays near-identical system prompts/tool defs on almost every request).
  `extract_prompt_corpus.py` also drops ANSI-escape-laden terminal captures, JSON-Lines-style log
  dumps, system-role message content, and bare high-entropy tokens by default
  (`--keep-ansi`/`--keep-log-dumps`/`--keep-system`/`--keep-entropy` to opt back in) -- these were
  found via per-chunk perplexity decomposition (`docs/moe-expert-count-analysis.md`) to dominate
  small eval samples without being genuinely representative text. The entropy filter only drops
  strings that are *nothing but* a session id / ISO timestamp / UUID / hash; the walker collects
  every leaf string of the log JSON, so those fields arrive standalone and pass every other filter
  (they were 3.1% of non-blank lines, and the earlier three filters *raised* their density from 196
  to 248 id32/MB by shrinking the id-free denominator). Embedded tokens are deliberately left
  alone -- masking them would swap unpredictable tokens for a repeated, trivially predictable
  placeholder.
- `prune_vocab.py` / `build_vocab_patch.py` -- BPE vocab pruning and patching tools.
- `extract_mtp_gguf.py` / `merge_mtp_gguf.py` -- split out or merge in a model's MTP/draft head as
  its own GGUF.
- `kld-run-pair.sh` / `kld-run-matrix.sh` / `kld-gen-reference.sh` -- KL-divergence quality
  comparison between quantizations/configs (pairwise or full matrix), against a reference. The
  matrix report table includes same-top-p and 99.9% KLD alongside mean KLD -- mean KLD is a
  stable statistic but is a poor detector of rare single-token argmax flips (e.g. one corrupted
  byte in a file path out of 10k tokens barely moves a corpus-wide mean); same-top-p is the
  direct flip-rate for that failure mode.
- `build_winpath_corpus.py` -- generate synthetic Windows-path-heavy text (agent-transcript-shaped:
  tool-call JSON blocks, prose, directory listings) for corpus eval. Default wikitext/prose
  corpora are forward-slash text and never exercise backslash-escape-collision positions (`\t`,
  `\r`, `\n`, `\b`, `\f` as path separator + first letter of a name, not the string escape they
  spell everywhere else) -- a real corruption of this kind was observed and traced to a rare
  sampled token at exactly one of those positions (see `data/logs/prompts/20260817_194601_451084
  .json`). `data/corpus/winpath/wiki-plus-winpath.raw` blends this with wikitext-2 for KLD/PPL
  sweeps that need both normal-prose coverage and this failure mode's coverage. (Both `data/`
  paths live on the machine running the docker stack, not on the desktop.)
- `compare-llama-bench.py` / `bench-models.sh` -- perf comparison/benchmarking harnesses.
- `bench-filter.py` / `bench-filter.sh` -- filter bench-results.tsv by regex on any column,
  sorted by median tg/s for finding the best config for a specific model/setting. Use as:
  `bench-filter.sh -- '-m=Qwen3\.6-27B' '--spec-draft-type-v=q8_0' --top 10`.

## Architecture notes

- **Now upstream -- not fork-specific anymore** (drop the "fork addition" framing when touching
  these): `common/fit.{h,cpp}` + `tools/fit-params/` (`common_fit_params()` auto-adjusts model/context
  params to fit free device memory, `-fit`/`--fit` CLI; this branch extends fit-params with
  `--fit-print` draft/MTP memory reporting and `--spec-draft-ctx-size`), `src/llama-ext.h` (upstream's
  staging header for experimental `llama.h` API -- additions here are still unstable; prefer
  promoting something to `llama.h` once it settles), `--ctx-checkpoints` context checkpoints (only
  matters for SWA/hybrid models -- Gemma-style sliding window, Mamba/hybrid), and
  `docs/speculative.md` / `docs/autoparser.md`.
- **`common/kv-cache-lru.{h,cpp}`** -- still user-local (beta): a session-aware LRU manager layered
  on top of `llama_memory_t` for multi-session prompt caching (keeps multiple sessions' KV alive,
  evicts the LRU session's tail under pressure instead of dropping everything on any cache miss).
  Design doc/test plan: `docs/test-plan-kv-cache-lru.md`.
- **`docs/qfn-perf/`** -- the perf-investigation directory for the current ROCm workstream.
  `00-STATE.md` is authoritative: read it before proposing, estimating, or measuring anything in
  this area (hardware, model, the per-kernel dispatch cost model). `README.md` has the
  build/launch/repro recipes; `tools/` holds the analysis scripts (`decode_window.py`,
  `kernel_summary.py`, `gpu_gaps.py`, `kernels_by_stream.py`, `prefill_window.py`, ...).
- **Hadamard folding gotcha (still live):** a Hadamard-folded model's MTP/NextN subgraph needs its
  *own* inverse-transform wiring after its embedding lookup (see `llama_model_qwen35::graph_mtp` in
  `src/models/qwen35.cpp`) -- the trunk path applying it in `llm_graph_context::build_inp_embd` does
  not cover MTP, which builds its own `ggml_get_rows()` independently. Missing this throws
  `Hadamard-latent table '...' is read without the inverse transform` / `failed to create MTP
  context` at load, not silently wrong output. The load-time guards live in `src/llama-context.cpp`.
- **Python GGUF tooling and fork-added types** -- the pip-installed `gguf` package (from
  `requirements.txt`) is upstream PyPI and does not know about fork-added `GGMLQuantizationType`
  members; it raises `ValueError: <id> is not a valid GGMLQuantizationType` on `GGUFReader` for any
  GGUF using one. Always run Python GGUF tooling with this repo's local `gguf-py/` taking priority
  (`PYTHONPATH=/app/gguf-py`, or the `sys.path.insert` pattern already used in `scripts/*.py`) --
  see `scripts/merge-mtp-gguf.sh` for the reference invocation. No fork-added *weight* type exists
  on `zac-stock` right now (`TURBO4_0` is KV-only and never appears in a GGUF), but the pattern
  still matters for anything patched here and is mandatory for the `zac` branch's tooling.
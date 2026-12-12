# MoE cache settings: plan (no code yet)

Goal: one clear set of settings for "who computes a cache miss", with good defaults, comparable to Strata's
`--pcie-frac` / `--pool-workers` / `--adapt-*`. Written 2026-12-11 from reading the code; nothing here is measured.

## 1. How it works today

Two lookup paths, chosen per layer in `llama_moe_cache_fork::build_lookup`:

| | Device lookup (+ doorbell) | Host path (`cpu_ids`) |
|---|---|---|
| Used when | the layer has **no** CPU map | the layer has a CPU map |
| CPU map exists when | -- | `--moe-cache-cpu-share` > 0 and the layer qualifies (`cpu_part`) |
| Ubatch size | up to 8 tokens (`max_tokens_dev`) | any |
| Who plans | GPU kernel, same token | host, after an ids read-back and sync |
| CPU miss | doorbell: leader + helper threads (`LLAMA_MOE_CACHE_CPU_THREADS`) | `ggml_get_rows(cpu_map)` + a CPU `mul_mat_id` split |
| Cache full needed | no | yes (share only applies once full) |

So the share flag silently selects the path. With share > 0 the device lookup (and the doorbell) is skipped on
every qualifying layer. The share is also a different quantity in each path: a fraction on the host path, a
count (`LLAMA_MOE_CACHE_ADMIT`, default 0 when swaps are on) on the device path.

Related variables and what they tune:

| Variable | Effect | Only meaningful when |
|---|---|---|
| `LLAMA_MOE_CACHE_CPU_THREADS` | pool size (1 leader + N-1 helpers); 0/unset = no doorbell at all | -- |
| `LLAMA_MOE_CACHE_CPU_PIN` | CPU list: first = leader, rest = helpers | threads > 0 |
| `LLAMA_MOE_CACHE_ADMIT` | misses per layer per lookup uploaded in-graph (layer stalls) | threads > 0 |
| `LLAMA_MOE_CACHE_ADMIT_GAIN` | CRF test on those in-graph admits | threads > 0 and ADMIT > 0 |
| `LLAMA_MOE_CACHE_SWAPS` | max CPU-computed experts promoted into VRAM between graphs (default 256 with threads) | threads > 0 |
| `LLAMA_MOE_CACHE_SWAP_GAIN` | promote only if CRF > gain x the victim's (default 1.5) | swaps > 0 |
| `LLAMA_MOE_CACHE_DEVICE` | `0` disables device lookup | -- |

Bad combinations that still run: `ADMIT=0` with `SWAPS=0` (cache frozen after warmup); `ADMIT_GAIN` with
`ADMIT=0` (ignored); any share > 0 with threads > 0 (doorbell built, never used).

## 2. Strata, for comparison

- **Miss split:** `--pcie-frac F` = fraction of misses read over PCIe; the rest go to the CPU pool. Probed
  at startup (0.15 on this card, 0.55 elsewhere), refined by PcieAuto from the pool's speed:
  `link / (link + k R)`, k 0.8-1.85, clamped 0.10..0.95. Realized share in the Swift MTP run was ~6% PCIe /
  94% CPU. PCIe-read experts are **not** cached.
- **Promotion:** `--adapt-every` (windows between swap passes), `--adapt-swaps` (default 96; our configs
  use 160), `--adapt-decay` (default 0.7; configs use 0.97), `--adapt-min-gain` (default **1.5**, same as
  our swap gain).
- **Threads:** `--pool-workers` default = physical cores minus the host thread; `--pool-affinity auto` = P-cores
  first on hybrid CPUs. Also `--host-core`, `--aux-cpus` (where non-worker threads run).
- On this machine: 7 workers on CPUs 1-7, host thread on 0, aux threads on 8-19.

## 3. Proposed settings

| Setting | Default | Applies when | Replaces |
|---|---|---|---|
| `--moe-cache-lookup auto\|device\|host` | `auto` (device where it can, else host) | always | `LLAMA_MOE_CACHE_DEVICE`, the "share selects the path" coupling |
| `--moe-cache-cpu-share F` | unset = per-path default (below) | both paths, same meaning: fraction of misses the CPU computes | share (host), `ADMIT`, `ADMIT_GAIN` |
| `--moe-cache-cpu-threads N` | auto = P-cores - 1 | share > 0 on the device path | `LLAMA_MOE_CACHE_CPU_THREADS` |
| `--moe-cache-cpu-pin LIST\|auto` | auto = P-cores 1..P-1 | same | `LLAMA_MOE_CACHE_CPU_PIN` |
| `--moe-cache-swaps N` | 160 | CPU share > 0 | `LLAMA_MOE_CACHE_SWAPS` |
| `--moe-cache-swap-gain F` | 1.5 | swaps > 0 | `LLAMA_MOE_CACHE_SWAP_GAIN` |

Stay as env vars (diagnostics / A/B kill switches): `LLAMA_MOE_LOGS_AFTER`, `LLAMA_MOE_CACHE_TRACE`,
`LLAMA_MOE_RANDOM_ROUTING`, `LLAMA_MOE_CACHE_IMPL`.

Rules: a flag that doesn't apply under the chosen mode is ignored **with one startup warning**, never silently.
The startup log prints the resolved values (lookup path, share, threads, pin, swaps, gain).

### Is one share right for both paths?

Probably not as a single *default*, even if it's one flag with one meaning:

- Device path = decode/verify band (up to 8 tokens). The CPU cost per miss is low (no sync, no split); the
  doorbell's fixed cost is ~229 us per ringing layer.
- Host path = anything wider, mostly prefill-width ubatches and any layer the doorbell can't serve. Each CPU
  miss pays a sync plus a CPU graph split, and a wide ubatch touches many experts. The 2026-11-24 sweep
  (`models.yaml`) found share 0 best there, at every cache size.

So: an explicit `--moe-cache-cpu-share F` applies to both. Unset, the device path defaults to **0.85**
(Strata's 1 - 0.15 starting point on this card) and the host path to **0**. The host-path default can't
cause a silent regression, because it keeps today's measured behaviour. Open question for later: a separate
`--moe-cache-cpu-share-wide` if the two ever need to differ when set explicitly.

### Share on the device path (kernel change, later)

Today the lookup kernel admits the first `budget` distinct new misses in token order. New rule: after ranking
distinct new misses (`n_new`), admit `n_up = n_new - round(share * n_new)`; the rest go to the CPU. No
per-layer carry state at first (simple, deterministic); a carry like the host path's `cpu_acc` can be added if
small `n_new` makes the realized share too coarse (at one token `n_new` is usually 0-2, so share 0.85 would
mostly mean "all CPU" for n_new <= 2).

`SWAPS`/`SWAP_GAIN` stay as they are, but are only active when some misses go to the CPU (they only promote
CPU-computed experts).

### Defaults for threads and pin (no live auto-tune)

- P-cores: `/sys/devices/cpu_core/cpus` (here `0-7`); E-cores: `/sys/devices/cpu_atom/cpus` (`8-19`). On a
  non-hybrid CPU fall back to physical cores.
- threads = P - 1 (here 7: leader + 6 helpers), pinned to P-cores 1..P-1, leaving core 0 for the main thread,
  which spins ~87% of the time waiting on GPU signals (perf doc 12). Same shape as Strata (7 workers on 1-7).
- Not ported for now: `--host-core`, `--aux-cpus`, PcieAuto refinement, `--adapt-every`/`--adapt-decay`.
  Our CRF half-life is a fixed 128 tokens; Strata's 0.97 at ~3 tokens/window is ~68 tokens (rough, counts may
  not be comparable).

## 4. Fair comparison with Strata: what still differs

1. PCIe-read experts: Strata reads them without caching; the fork's in-graph upload fills a slot and evicts.
   Exact parity needs a read-through (cold-read) path in the MoE MMVQ kernels. Not part of this plan.
2. CPU kernels and core type: Strata's pool runs on P-cores with its own kernels; ours ran on E-cores 8-19.
   Re-run after the P-core default so the first comparison isn't an E-core one.
3. Swap cadence: fork swaps every graph (cap 256), Strata every `--adapt-every` windows (cap `--adapt-swaps`).

## 5. Validation plan (before and after)

Measure first, with the current env vars, so the new defaults have a baseline. Machine is unstable: durable dir
(`~/tmp/llama-ab`), results written incrementally, resumable arms. Same non-zero temperature (~0.8) for
llama vs Strata, not greedy.

Arms (Swift IQ3_XXS, no-spec and MTP, 7900 XT):

| Arm | Setting |
|---|---|
| A (current) | 12 threads on 8-19, ADMIT unset |
| B | 7 threads on 1-7, ADMIT unset (P-core effect alone) |
| C | 7 threads on 1-7, `ADMIT=1`, `SWAPS=0` |
| D | 7 threads on 1-7, `ADMIT=64` |
| E | `CPU_THREADS=0` (all upload, no doorbell) |
| F | `LLAMA_MOE_CACHE_IMPL=upstream`, share 0 |

Record per run: decode t/s, hit rate, realized CPU share (`stats_small.cpu` / misses), doorbell us.

## 6. Open items

- Keep the old env vars as deprecated aliases for a release, or remove outright?
- Does the share flag need a per-layer or per-device form on multi-GPU? (Not on this machine.)
- `cpu_part` excludes LoRA, rotated (Hadamard) experts and weight-before-FFN layers; those stay on the host
  path or the GPU. Check that Gyro/Hadamard models still get the device path where they qualify.

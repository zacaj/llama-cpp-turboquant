# Test Plan: LRU KV Cache Manager

## Overview

This document describes the test plan for the LRU-aware KV cache manager implemented in `common/kv-cache-lru.h` and `common/kv-cache-lru.cpp`. The test binary is `tests/test-kv-cache-lru.cpp`.

## Building

```bash
# From the project root, inside the CUDA build container:
docker run --rm --entrypoint /bin/bash --gpus all \
  -v /mnt/llm/llama-cpp-turboquant:/work \
  llama-cpp-build:latest -c '
cd /work &&
cmake -B build-test \
  -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_BACKEND_DL=OFF \
  -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_USEFUL_QUANTS=ON -DLLAMA_BUILD_TESTS=ON \
  -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" . &&
cmake --build build-test -j$(nproc) -- test-kv-cache-lru
'
```

## Running

**Note:** `/mnt/llm` is mounted `noexec` on this host, which blocks executing any
binary bind-mounted from it (including into a container) - the direct-exec
form below will fail with "permission denied" or "failed to map segment from
shared object". Copy the build output into the container's own writable
layer first, then run it from there:

```bash
docker run --rm --entrypoint /bin/bash --gpus all \
  -v /mnt/llm/llama-cpp-turboquant:/work:ro \
  -v /mnt/llm/llama.cpp/models:/models:ro \
  llama-cpp-build:latest -c '
    mkdir -p /tmp/testbin && cp /work/build-test/bin/* /tmp/testbin/ &&
    chmod +x /tmp/testbin/test-kv-cache-lru &&
    LD_LIBRARY_PATH=/tmp/testbin /tmp/testbin/test-kv-cache-lru /models/<model_path>/model.gguf
  '
```

Only one model fits in 16 GB VRAM at a time - stop the running server
container first (`docker compose stop llama-cpp`, then `docker compose start
llama-cpp` when done) if it's already holding a model on the GPU.

Non-Qwen models (e.g. for testing against a dense, non-hybrid architecture)
are available under `/mnt/2025/NTFS` - mount it alongside `/models` as a
second read-only volume, e.g. `-v /mnt/2025/NTFS:/models2:ro`, and point the
binary at `/models2/Llama-3.2-3B-Instruct-Q8_0.gguf`.

## Test Cases

### Test 1: Basic Caching
**Purpose:** Verify that tokens are cached on first decode.

**Steps:**
1. Create a `kv_cache_lru` manager with default config.
2. Tokenize a short prompt: "The quick brown fox jumps over the lazy dog".
3. Call `cache.decode_prompt(tokens, n_cached)`.
4. Verify return code is 0 (success).
5. Verify `n_cached == 0` (no tokens were pre-cached).
6. Verify `cache.get_n_cached_tokens() == tokens.size()`.

**Expected outcome:** All tokens are stored in cache after first decode.

---

### Test 2: Cache Hit
**Purpose:** Verify cache hit behavior on repeated prompt.

**Steps:**
1. Create a `kv_cache_lru` manager.
2. Tokenize a prompt: "Testing cache hit detection".
3. Call `decode_prompt()` — first decode (cold cache).
4. Call `decode_prompt()` again with the same tokens.
5. Verify the behavior is consistent with appending to existing cache.

**Expected outcome:** The second decode recognizes the existing session and appends (current behavior). In future iterations, this should detect the cache hit and return early.

---

### Test 3: Multiple Sessions
**Purpose:** Verify different session keys get different seq_ids.

**Steps:**
1. Create a `kv_cache_lru` manager.
2. Call `get_or_create_seq_id("session_a")`.
3. Call `get_or_create_seq_id("session_b")`.
4. Verify `seq_a != seq_b`.

**Expected outcome:** Different session keys map to different seq_ids.

Note: this only checks seq_id allocation, not actual decoding into two
sessions - see Test 7, which now exercises `decode_prompt(..., session_key)`
for two real sessions concurrently (this parameter didn't exist until the
2026-07-14 fixes below).

---

### Test 4: Eviction
**Purpose:** Test eviction under cache pressure.

**Steps:**
1. Create a `kv_cache_lru` manager with `max_sessions = 2`.
2. Call `evict_if_needed(n_tokens)` on an empty cache.
3. Verify the call succeeds without error (nothing to evict).

**Expected outcome:** `evict_if_needed` returns gracefully when cache is empty.

**Future expansion:** Fill cache with multiple sessions, then trigger eviction and verify LRU session is targeted.

---

### Test 5: Clear
**Purpose:** Verify `clear()` removes all cached tokens.

**Steps:**
1. Create a `kv_cache_lru` manager.
2. Decode a prompt to populate the cache.
3. Verify `cache.get_n_cached_tokens() > 0`.
4. Call `cache.clear()`.
5. Verify `cache.get_n_cached_tokens() == 0`.

**Expected outcome:** All cached tokens are removed.

---

### Test 6: Prefix Preservation
**Purpose:** Verify eviction removes tail, preserves prefix when the underlying
memory supports it - falls back to full-session eviction when it doesn't.

**Steps:**
1. Create a `kv_cache_lru` manager with `max_sessions = 0` (unlimited).
2. Decode a long prompt to populate the cache.
3. Record `n_before = cache.get_n_cached_tokens()`.
4. Compute `available = llama_n_ctx(ctx) - n_before - cfg.reserved_tail` and call
   `cache.evict_if_needed(available + 1)` - `evict_if_needed(n)` means "make room
   for `n` more incoming tokens", not "shrink to n tokens total", so requesting
   just past the actual remaining headroom is what forces real eviction in the
   (mostly empty) 512-token test context. `n_before + 1` (the original approach)
   is a no-op here since a 27-token session leaves hundreds of free slots.
5. Record `n_after = cache.get_n_cached_tokens()`.
6. Verify `n_after < n_before` (some tokens were evicted).
7. Verify EITHER `n_after >= n_before / 2 - 1` (prefix preserved) OR `n_after == 0`
   (full-session fallback - see below).

**Expected outcome:** Tail tokens are evicted and the prefix remains in cache,
*if* the session's memory supports partial removal. On this fork, recurrent/SSM
state (e.g. Gated Delta Net layers, used by every locally available Qwen3.5/3.6
model) can only be rolled back partially if the context was built with spare
`n_rs_seq` snapshot capacity (an experimental feature currently wired to
speculative-decoding config, not exposed as a plain option) - `llama_memory_seq_rm`
with a partial range returns `false` and changes nothing otherwise. `evict_session_tail`
originally didn't check this, so `evict_if_needed` could silently report success
without freeing any real space; it's now fixed to detect a no-op partial
eviction and fall back to evicting the session in full, which is what this test
actually observes end to end against the local models.

---

### Test 7: Session Isolation Under `--kv-unified`
**Purpose:** Verify that evicting one session never corrupts or truncates a
different session's cached tokens when the context is built with
`kv_unified = true` (sequences may share physical cache cells rather than
each getting an isolated range - several production server configs in
`docker-compose.yml` combine `--kv-unified` with hybrid GDN models, so this
combination matters).

**Steps:**
1. Build a *separate* context with `kv_unified = true` and `n_parallel = 2`
   (see note below on why `n_parallel` matters).
2. Call `cache.decode_prompt(tokens_a, n_cached_a, "session_a")`, then
   `cache.decode_prompt(tokens_b, n_cached_b, "session_b")`.
3. Record each session's last cached position via
   `llama_memory_seq_pos_max(cache.memory(), seq_id)`.
4. Compute `available` the same way as Test 6 and call
   `cache.evict_if_needed(available + 1)` - session A (decoded and
   accessed first, so LRU) is the eviction target.
5. Verify session B's last position is unchanged.
6. Verify session A's token count decreased.

**Expected outcome:** Session A is trimmed or fully evicted (same
memory-type-dependent behavior as Test 6); session B is never touched.
Confirmed on both a hybrid GDN model (fallback-to-full-eviction path, session
B untouched) and a dense model (genuine partial-prefix eviction, session B
still untouched) - session isolation holds under `kv_unified` either way.

**Note on `n_parallel`:** `kv_cache_lru` assigns each session its own
`seq_id`, but the context caps live `seq_id`s via `n_seq_max` (set from
`common_params.n_parallel`, default `1`). Decoding into any session beyond
the first fails outright ("failed to find a memory slot") unless the caller
sizes `n_parallel` for the number of concurrent sessions it intends to track
- this isn't validated or documented by `kv_cache_lru` itself, so it's an easy
footgun for real deployments. Test 7 sets `n_parallel = 2` for its two
sessions.

---

## Manual Integration Tests

These tests require running the actual server/chat application and verifying behavior end-to-end.

### Integration Test 1: Session Coexistence
1. Start the server with LRU cache enabled.
2. Send prompt A: "What is the capital of France?"
3. Send prompt B (different session key): "What is the capital of Germany?"
4. Send prompt A again.
5. **Expected:** Prompt A should be served from cache (not recomputed from scratch).

### Integration Test 2: Eviction Under Pressure
1. Start the server with a small context size (e.g., 512 tokens).
2. Fill cache with 3-4 different sessions.
3. Send a new prompt that requires more space.
4. **Expected:** LRU session has its tail evicted, prefix preserved. Other sessions remain.

### Integration Test 3: Prefix Recovery
1. Fill cache with session A (long prompt).
2. Trigger eviction that partially evicts session A.
3. Send a new prompt that matches the remaining prefix of session A.
4. **Expected:** The remaining prefix is matched and used as cache hit, only the evicted tail needs recomputation.

### Integration Test 4: Clear All
1. Fill cache with multiple sessions.
2. Send a "clear" command (or restart context).
3. Send any prompt.
4. **Expected:** Cache is empty, prompt is computed from scratch.

## Known Limitations / Future Work

| Area | Current State | Future |
|------|---------------|--------|
| `decode_prompt` cache detection | Doesn't detect full cache hit | Compare incoming tokens against cached tokens |
| Eviction strategy | Tail fraction of LRU session | Configurable: tail fraction, prefix min size, score-based |
| Session key source | Manual/hardcoded | Derived from conversation ID or request metadata |
| Concurrent access | Not thread-safe | Add mutex protection |
| `available_slots()` | Private method | Expose as public for monitoring |
| Partial tail eviction on recurrent/hybrid memory | Falls back to evicting the whole session (correct, but loses the prefix too) | Wire up `n_rs_seq` rollback capacity for these sessions so partial eviction actually works on Gated Delta Net / hybrid models, not just plain attention KV cache |
| Large prompts | `decode_prompt`/`decode_continuation` submit the whole prompt as one `llama_batch`, no chunking to `n_ubatch` | Split prompts larger than `n_ubatch` into multiple decode calls |
| `n_seq_max` sizing | Caller must size `common_params.n_parallel` for the number of concurrent sessions; `kv_cache_lru` doesn't check or document this (see Test 7) | Validate `n_seq_max` against expected session count at construction, or surface a clear error instead of failing deep inside `llama_decode` |

## Bugs found and fixed while testing (2026-07-14)

The initial implementation did not build/run cleanly. In order of discovery:

1. **Double-free / heap corruption**: the manual `llama_batch` construction in
   `decode_prompt`/`decode_continuation` reassigned `batch.seq_id[i]` to alias
   `batch.seq_id[0]` for every token instead of writing into the pre-allocated
   `batch.seq_id[i][0]` slot (compare `common_batch_add` in `common/common.cpp`,
   which does this correctly). `llama_batch_free` then freed the same address
   once per token, corrupting the heap on any multi-token prompt.
2. **`batch.n_tokens` was never set**, so it stayed `0` and every `llama_decode`
   call failed immediately with "n_tokens == 0" - no prompt was ever actually
   decoded, independent of bug 1.
3. **Dead code** in `decode_continuation` (an empty first loop, superseded by a
   "Redo:" comment and a second loop) - removed.
4. **`tests/CMakeLists.txt`** wired the ctest target with `ARGS -m
   "${MODEL_DEST}"`, but `main()` reads `argv[1]` directly with no flag parsing
   - `ctest -R test-kv-cache-lru` would load a model literally named `-m`. Fixed
   to pass the bare path.
5. **Test isolation**: all 6 tests share one `llama_context`/KV memory, but each
   test constructs its own `kv_cache_lru` with `next_seq_id` starting at 0. Test
   2 onward collided with leftover cached tokens at seq_id 0 from Test 1's run,
   tripping llama.cpp's "inconsistent sequence positions" check. Fixed by
   calling `llama_memory_clear(llama_get_memory(ctx), true)` at the start of
   each test.
6. **Test 6's eviction trigger was a no-op**: `evict_if_needed(n_before + 1)`
   asks for room for `n_before + 1` *additional* tokens, not "evict down to
   that many" - trivially satisfied by the 512-token test context's headroom
   regardless of what's cached. Fixed to request just past the actual
   remaining headroom (see Test 6 above).
7. **`evict_if_needed` could report success without freeing anything**:
   `evict_session_tail` ignored `llama_memory_seq_rm`'s return value, and the
   caller decremented its "needed" counter by the *requested* eviction amount
   regardless of what was actually freed. On recurrent/hybrid memory without
   rollback capacity, partial tail removal silently fails and changes nothing,
   so the manager could believe it had freed space when it hadn't. Fixed to
   measure the actual token-count delta and fall back to evicting the whole
   session if partial removal made no progress.
8. Two `%d`-vs-`size_t` format-string warnings (one already noted below, one
   in `decode_prompt`'s eviction-failure log) - fixed with explicit casts.

After these fixes, all 6 unit tests pass against
`Qwen3.6-27B-UD-IQ3_XXS-MTP-unsloth.gguf` (hybrid attention + Gated Delta Net
architecture, the only model family available locally at the time). Bug 7 in
particular would not have surfaced without decoding against a real
hybrid-architecture model - it's invisible on paper and would have shipped as
a silent eviction no-op in production.

## Test 7 and further fixes (same day, follow-up)

Added Test 7 (`--kv-unified` session isolation, see above) and got access to
non-Qwen models under `/mnt/2025/NTFS`. Writing Test 7 surfaced two more real
issues:

9. **`decode_prompt` needed a real session-key parameter to test multi-session
   decode at all.** It was still hardcoded to `"default"`; the first attempt at
   Test 7 worked around this by driving `llama_decode` directly for each
   session, which skipped `kv_cache_lru`'s own bookkeeping (`cached_session.pos_max`
   never got updated), so `evict_if_needed` saw two sessions with no cached
   tokens and evicted nothing. Fixed properly by giving `decode_prompt` a
   `session_key` parameter (default `"default"`, so existing callers are
   unaffected) instead of routing around the class - this was already the
   #1 item in Known Limitations above.
10. **`n_seq_max` (`common_params.n_parallel`, default `1`) blocks any second
    session outright** - `llama_decode` fails with "failed to find a memory
    slot" the moment a second distinct `seq_id` is used, since the context
    wasn't sized for it. `kv_cache_lru` doesn't check or document this
    anywhere. Fixed the test by setting `n_parallel = 2`; added a prerequisite
    note to `kv-cache-lru.h` and a Known Limitations entry, since this would
    silently break multi-session caching (the whole point of this manager) in
    any real deployment that didn't happen to set `--parallel` high enough.

All 7 tests now pass against both:
- `Qwen3.6-27B-UD-IQ3_XXS-MTP-unsloth.gguf` (hybrid GDN, matches production
  configs that combine `--kv-unified` with this model family) - Test 6/7
  exercise the fallback-to-full-eviction path.
- `Llama-3.2-3B-Instruct-Q8_0.gguf` from `/mnt/2025/NTFS` (plain dense
  attention, no MoE, no recurrent layers) - Test 6/7 exercise *genuine*
  partial prefix-preserving eviction (e.g. Test 7: session A trimmed 13 -> 6
  tokens while session B's position stayed completely unchanged), confirming
  the non-fallback code path actually works, not just its safety net.

MoE vs. dense was not worth testing separately: `kv_cache_lru` only calls
`llama_batch`/`seq_id`/`llama_memory_*` APIs, which are orthogonal to FFN
expert routing. The variable that actually matters is memory architecture
(plain KV cache vs. recurrent/hybrid), which the two models above already
cover on opposite ends.

# Bench Filter Usage Guide

`bench-filter.py` lets you quickly find the best configuration for a specific model by filtering `bench-results.tsv` by any column using regex patterns, with results sorted by median tokens/second.

## Basic Usage

```bash
# Inside the llama-cpp container:
python3 scripts/bench-filter.py --top 5 -- [FILTERS...]

# Or via the shell wrapper from the host:
scripts/bench-filter.sh --top 5 -- [FILTERS...]
```

Filters are specified as `COLUMN_NAME=REGEX_PATTERN`. Use `--` to separate option flags from filters.

## Examples

### Find best config for a specific model

```bash
# Top 5 configs for Qwen3.6-27B
python3 scripts/bench-filter.py --top 5 -- '-m=Qwen3\.6-27B'

# Best Agents-A1 configurations
python3 scripts/bench-filter.py --top 10 -- '-m=Agents'
```

### Filter by test dataset

```bash
# Only short-prompt results (ps.json)
python3 scripts/bench-filter.py --top 5 -- 'log_file=ps\.json'

# Only medium-prompt results (p50.json)
python3 scripts/bench-filter.py --top 5 -- 'log_file=p50'
```

### Filter by KV cache configuration

```bash
# Only turbo3 K/V cache
python3 scripts/bench-filter.py --top 5 -- '--spec-draft-type-v=turbo3'

# Only Q8_0 V cache
python3 scripts/bench-filter.py --top 5 -- '--spec-draft-type-v=q8_0'
```

### Combine multiple filters (AND logic)

```bash
# Agents model + turbo4 draft + p50 prompts
python3 scripts/bench-filter.py --top 5 -- \
  '-m=Agents' \
  '--spec-draft-type-v=turbo4' \
  'log_file=p50'

# Qwen models + short prompts
python3 scripts/bench-filter.py --top 10 -- \
  '-m=Qwen' \
  'log_file=ps\.json'
```

### Advanced patterns

```bash
# Any Qwen 27B model (different quantization variants)
python3 scripts/bench-filter.py --top 5 -- '-m=Qwen.*27B'

# Find anything with good throughput (>80 tg/s)
python3 scripts/bench-filter.py --top 5 -- 'tg_median=[89][0-9]'
```

## Output

Results are printed to stdout as TSV, sorted by `tg_median` (median tokens/second) in descending order.
The `Found N matching rows` message is printed to stderr so it doesn't interfere with piping.

## Options

- `--top N`: Show only top N results by median throughput (default: all)
- `-o, --output FILE`: Write results to a file instead of stdout
- `-i, --input PATH`: Read from a different TSV file (default: `data/prompt-logger/bench-results.tsv`)

## Important Columns

- `-m`: Model file path (main model)
- `log_file`: Which prompt dataset was used (ps.json, p50.json, etc.)
- `--spec-draft-type-k`, `--spec-draft-type-v`: KV cache types
- `tg_median`: **Median tokens/second** — the primary performance metric (higher is better)
- `tg_min`/`tg_max`: Min/max throughput across runs
- `draft_median`: Speculative draft throughput
- `num_runs`: How many times the config was run
- Various sampling/generation parameters

## Tips

- Column names are CLI argument names prefixed with `--` (e.g., `--spec-draft-type-v`), or unprefixed for metadata like `log_file`, `-m`, `timestamp`, etc.
- Regex is PCRE-compatible (Python `re` module)
- Use escaping for special chars: `\.` for literal dot, `\(` for literal paren
- Combine filters with AND logic (all must match); to OR different patterns, run separate queries and combine

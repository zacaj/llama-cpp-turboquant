#!/bin/bash
# Compare tensor types across 2+ plan TSVs (gguf-layer-quants.sh output).
# Shows only tensors where types differ, plus a per-file type-summary breakdown.
#
# Usage: compare-plan-types.sh <plan1.tsv> <plan2.tsv> [<plan3.tsv> ...]
#
# Filenames are looked up under PLAN_DIR (default: /mnt/2508/Archive) unless
# given as absolute paths.
set -euo pipefail

PLAN_DIR="${PLAN_DIR:-/mnt/2508/Archive}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec python3 "$SCRIPT_DIR/compare_plan_types.py" "$@"

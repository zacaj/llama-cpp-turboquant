#!/usr/bin/env python3
"""Compare two MoE expert activation profiles (from moe-expert-profile.sh) to see how
much a fine-tune's expert routing diverges from another model sharing the same base
architecture and expert count -- e.g. before reusing one model's pruning list on another.

Input format is the wide profile CSV (plain or .weighted.csv):
  rank,expert,total_count,pct,layer_0,layer_1,...,layer_N

For each shared layer, reports:
  - Spearman rank correlation between the two models' per-expert activation values
    (1.0 = identical ranking, 0.0 = no relationship, negative = inverted)
  - Overlap of the bottom-N (lowest-activation, i.e. prune-candidate) experts between
    the two models, as a fraction of N

A low correlation or low bottom-N overlap on a layer means pruning experts chosen from
one model's profile would likely remove different (and possibly load-bearing) experts
on the other model -- profile each model separately rather than reusing one's pruning
list, in that case.

Usage:
  python scripts/compare_moe_profiles.py a.weighted.csv b.weighted.csv -n 52
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_profile(path: Path) -> dict[int, dict[int, float]]:
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty")
        layer_cols = [c for c in reader.fieldnames if c.startswith('layer_')]
        rows = list(reader)
    if not layer_cols:
        raise ValueError(f"No layer_* columns found in {path}")
    layers: dict[int, dict[int, float]] = {}
    for c in layer_cols:
        layer_idx = int(c.removeprefix('layer_'))
        layers[layer_idx] = {int(row['expert']): float(row[c]) for row in rows}
    return layers


def spearman(a: dict[int, float], b: dict[int, float]) -> float:
    experts = sorted(a)
    rank_a = {e: r for r, e in enumerate(sorted(experts, key=lambda e: a[e]))}
    rank_b = {e: r for r, e in enumerate(sorted(experts, key=lambda e: b[e]))}
    n = len(experts)
    if n < 2:
        return float('nan')
    d2 = sum((rank_a[e] - rank_b[e]) ** 2 for e in experts)
    return 1 - (6 * d2) / (n * (n * n - 1))


def bottom_n_overlap(a: dict[int, float], b: dict[int, float], n: int) -> float:
    bottom_a = {e for e, _ in sorted(a.items(), key=lambda kv: kv[1])[:n]}
    bottom_b = {e for e, _ in sorted(b.items(), key=lambda kv: kv[1])[:n]}
    return len(bottom_a & bottom_b) / n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile_a", type=Path)
    parser.add_argument("profile_b", type=Path)
    parser.add_argument("-n", "--num-experts", type=int, default=52,
                         help="Bottom-N (prune-candidate) set size to compare (default 52)")
    args = parser.parse_args()

    a = load_profile(args.profile_a)
    b = load_profile(args.profile_b)

    shared_layers = sorted(set(a) & set(b))
    missing_a = sorted(set(b) - set(a))
    missing_b = sorted(set(a) - set(b))
    if missing_a:
        print(f"Layers only in {args.profile_b.name}: {missing_a}")
    if missing_b:
        print(f"Layers only in {args.profile_a.name}: {missing_b}")

    print(f"{'layer':>6} {'spearman':>10} {'bottom-' + str(args.num_experts) + ' overlap':>18}")
    corrs = []
    overlaps = []
    for layer in shared_layers:
        rho = spearman(a[layer], b[layer])
        overlap = bottom_n_overlap(a[layer], b[layer], args.num_experts)
        corrs.append(rho)
        overlaps.append(overlap)
        print(f"{layer:>6} {rho:>10.3f} {overlap:>18.3f}")

    avg_rho = sum(corrs) / len(corrs)
    avg_overlap = sum(overlaps) / len(overlaps)
    print(f"\n{len(shared_layers)} shared layers -- avg spearman = {avg_rho:.3f}, "
          f"avg bottom-{args.num_experts} overlap = {avg_overlap:.3f}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Compare tensor types across 2+ .tsv plan files from gguf-layer-quants.sh.

Usage:
    python3 compare_plan_types.py file1.tsv file2.tsv [file3.tsv ...]

Each TSV should have the columns: layer  tensor  type  shape  n_bytes
(Path auto-resolved under PLAN_DIR if not absolute.)
"""

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

QUANT_ORDER = [
    "F16", "F32",
    "Q2_K", "Q2_XXS",
    "Q3_K", "Q3_XXS", "Q3_XS", "Q3_S", "Q3_M",
    "Q4_K", "Q4_0", "Q4_1", "Q4_XS", "Q4_XXS",
    "Q5_K", "Q5_0", "Q5_1",
    "Q6_K", "Q6_0",
    "Q8_K", "Q8_0",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
    "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M",
    "IQ4_XXS", "IQ4_XS", "IQ4_S", "IQ4_M",
    "TQ2_0", "TQ2_1", "TQ2_2", "TQ3", "TQ3+",
]

TYPE_RANK = {t: i for i, t in enumerate(QUANT_ORDER)}

# ANSI colors (only when stdout is a tty)
USE_COLOR = sys.stdout.isatty()


def color(type_name):
    """Return an ANSI color code based on quant type family."""
    if not USE_COLOR:
        return ""
    if type_name.startswith("IQ"):
        return "\033[96m"  # cyan
    elif type_name.startswith("TQ"):
        return "\033[93m"  # yellow
    elif type_name == "F32":
        return "\033[90m"  # dim
    elif type_name.startswith("Q") and "K" in type_name:
        return "\033[92m"  # green
    else:
        return "\033[37m"  # white


def diff_color(t_old, t_new):
    """Return ANSI color for a type change (red=downgrade, green=upgrade)."""
    if not USE_COLOR:
        return ""
    r_old = TYPE_RANK.get(t_old, 999)
    r_new = TYPE_RANK.get(t_new, 999)
    if r_new < r_old:
        return "\033[91m"  # red  (downgraded / less precision)
    elif r_new > r_old:
        return "\033[92m"  # green (upgraded / more precision)
    return ""


RESET = "\033[0m" if USE_COLOR else ""
BOLD = "\033[1m" if USE_COLOR else ""

# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------

def parse_tsv(path):
    """Return {tensor_name: {layer, type, shape, n_bytes}} for one file."""
    data = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            name = row["tensor"].strip()
            data[name] = {
                "layer": row["layer"].strip(),
                "type": row["type"].strip(),
                "shape": row["shape"].strip(),
                "n_bytes": int(row["n_bytes"].strip()),
            }
    return data

# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare_files(file_paths):
    files = {}
    for fp in file_paths:
        stem = Path(fp).with_suffix("")
        files[fp] = {"label": stem.name, "data": parse_tsv(fp)}

    # Flat list in order for indexed access
    file_list = list(file_paths)

    # Collect all tensor names (union across files)
    all_tensors = set()
    for info in files.values():
        all_tensors.update(info["data"].keys())

    # --- Per-file totals ---
    print(f"\n{BOLD}{'File':<50} {'Tensors':>8} {'Total Size':>16}{RESET}\n")
    for fp, info in files.items():
        total = sum(e["n_bytes"] for e in info["data"].values())
        print(f"  {info['label']:<48} {len(info['data']):>8} {total:>16,}")

    # --- Differences ---
    diffs = []  # (layer, tensor, [(fp, type)])
    for tensor in sorted(all_tensors):
        types_by_file = {}
        for fp, info in files.items():
            if tensor in info["data"]:
                types_by_file[fp] = info["data"][tensor]["type"]
            else:
                types_by_file[fp] = "<missing>"

        unique_types = set(v for v in types_by_file.values() if v != "<missing>")
        if len(unique_types) > 1 or "<missing>" in types_by_file.values():
            layer = ""
            for fp, info in files.items():
                if tensor in info["data"]:
                    layer = info["data"][tensor]["layer"]
                    break
            diffs.append((layer, tensor, [(fp, types_by_file[fp]) for fp in file_paths]))

    if not diffs:
        print("\n  All tensor types are identical across files.")
        return

    # --- Per-file size delta vs first file ---
    first_info = next(info for info in files.values())
    first_total = sum(e["n_bytes"] for e in first_info["data"].values())
    print(f"\n{BOLD}{'File':<50} {'Delta vs first':>15}{RESET}\n")
    for fp, info in files.items():
        total = sum(e["n_bytes"] for e in info["data"].values())
        delta = total - first_total
        sign = "+" if delta >= 0 else ""
        print(f"  {info['label']:<48} {sign}{delta:>{12,}} bytes")

    # --- Diff table ---
    col_widths = [max(len(files[fp]["label"]), 6) for fp in file_paths]

    print(f"\n{BOLD}{'=' * 5}{RESET} Tensor Type Differences {'=' * 30}{RESET}")

    # Column headers
    header_row = f"  {'tensor':<45}"
    for i, fp in enumerate(file_paths):
        w = col_widths[i]
        header_row += f" {files[fp]['label']:<{w}}"
    print(header_row)
    print(f"  {'-' * 45}" + " " + "-".join("-" * (w + 1) for w in col_widths))

    # Group diffs by layer
    current_layer = None
    for layer, tensor, type_list in diffs:
        if layer != current_layer:
            current_layer = layer
            print(f"\n  {BOLD}Layer {current_layer}{RESET}")

        parts = [f"  {tensor:<45}"]
        for i, (fp, t) in enumerate(type_list):
            w = col_widths[i]
            c = color(t)
            parts.append(f" {c}{t:<{w}}{RESET}")
        print("".join(parts))

    # --- Type summary per file ---
    print(f"\n{BOLD}{'=' * 5}{RESET} Type Summary per File {'=' * 15}{RESET}\n")

    for fp, info in files.items():
        type_counts = defaultdict(int)
        type_bytes = defaultdict(int)
        for entry in info["data"].values():
            type_counts[entry["type"]] += 1
            type_bytes[entry["type"]] += entry["n_bytes"]

        print(f"  {BOLD}{info['label']}{RESET}")
        for qt in QUANT_ORDER:
            if qt in type_counts:
                print(f"    {qt:<12} {type_counts[qt]:>4} tensors  {type_bytes[qt]:>12,} bytes")
        # Unknown types
        for t in sorted(type_counts):
            if t not in QUANT_ORDER:
                print(f"    {t:<12} {type_counts[t]:>4} tensors  {type_bytes[t]:>12,} bytes")
        print()


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    plan_dir = os.environ.get("PLAN_DIR", "/mnt/2508/Archive")
    paths = []
    for arg in sys.argv[1:]:
        if arg.startswith("/"):
            paths.append(arg)
        else:
            paths.append(f"{plan_dir}/{arg}")

    compare_files(paths)


if __name__ == "__main__":
    main()

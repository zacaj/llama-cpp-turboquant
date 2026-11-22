#!/usr/bin/env python3
"""Extract deduplicated text content from prompt-logger JSON dumps into a
plain-text corpus, e.g. for BPE vocab pruning (see prune_vocab.py) or
imatrix/perplexity calibration.

Recursively walks each JSON log file's structure and collects every leaf
string value at least --min-len characters long, deduplicating exact matches
across the whole log directory. These logs replay near-identical system
prompts and tool definitions on almost every request (see dedup-prompt-logs.py
for whole-file dedup of that); this dedups at the string level instead, which
is what keeps the corpus a manageable size rather than N-times redundant.

Four categories of content are filtered out by default, since they were
found (via per-chunk perplexity decomposition, see docs/moe-expert-count-
analysis.md) to be pathological outliers rather than representative text --
raw terminal captures and huge near-duplicate system-prompt boilerplate
dominate a small eval sample out of proportion to how informative they are,
and structured log dumps carry a lot of genuinely unpredictable entropy
(UUIDs, epoch timestamps) that no model size or quant level will fix:
  - strings containing ANSI escape sequences (colored terminal output)
  - strings that are mostly JSON-Lines-style log dumps (stdout/log capture)
  - system-role message content (harness/project instructions, not organic
    generated text; disable with --keep-system)
  - strings that are nothing but a high-entropy token: a bare session id,
    ISO-8601 timestamp, UUID or hash, with no surrounding text
Use --keep-ansi / --keep-log-dumps / --keep-system / --keep-entropy to opt
back in.

The entropy filter deliberately only drops *bare* strings, and does not mask
tokens embedded in surrounding text. The log walker collects every leaf string
of the log JSON, so session-id and timestamp fields arrive as standalone
strings that pass every other filter -- measured on prompt_corpus.txt, 93% of
32-char ids and 99.7% of microsecond timestamps were bare, 3.1% of all
non-blank lines. Conversely 100% of UUIDs were embedded, nearly all inside
/tmp/claude-<n>/.../<uuid>/... paths, which is representative traffic; masking
those would swap unpredictable tokens for a repeated, trivially predictable
placeholder and skew perplexity the other way.

Usage:
  python scripts/extract_prompt_corpus.py data/logs/prompts/ corpus.txt
"""

from __future__ import annotations

import re
import sys
import json
import argparse
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
JSON_LINE_RE = re.compile(r"^\s*\{.*\}\s*$")

# A whole line that is one high-entropy token and nothing else. Anchored on
# purpose: see the module docstring on why embedded tokens are left alone.
BARE_ENTROPY_RE = re.compile(
    r"^(?:"
    r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"   # UUID
    r"|[0-9a-fA-F]{32,64}"                                     # md5/sha1/sha256 hex
    r"|\d{4}-\d{2}-\d{2}[T ][\d:.]+(?:Z|[+-]\d{2}:?\d{2})?"    # ISO-8601 timestamp
    r"|(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])"         # session id: must mix
    r"[A-Za-z0-9_-]{20,}"                                      #   letters and digits
    r")$"
)


def has_ansi_escapes(s: str) -> bool:
    return bool(ANSI_RE.search(s))


def is_bare_entropy(s: str, min_lines: int = 4, threshold: float = 0.5) -> bool:
    """True if s carries no predictable text: either it is itself a single
    high-entropy token, or it is a multi-line block that is mostly such tokens
    (an id/timestamp column dumped one per line)."""
    stripped = s.strip()
    if BARE_ENTROPY_RE.match(stripped):
        return True
    lines = [l.strip() for l in stripped.splitlines() if l.strip()]
    if len(lines) < min_lines:
        return False
    entropy_like = sum(1 for l in lines if BARE_ENTROPY_RE.match(l))
    return entropy_like / len(lines) >= threshold


def is_structured_log_dump(s: str, min_lines: int = 4, threshold: float = 0.3) -> bool:
    """True if a large fraction of s's non-blank lines are standalone JSON objects
    (pino/bunyan-style log lines, stdout capture of structured logging)."""
    lines = [l for l in s.splitlines() if l.strip()]
    if len(lines) < min_lines:
        return False
    json_like = 0
    for l in lines:
        if JSON_LINE_RE.match(l):
            try:
                json.loads(l)
                json_like += 1
            except (json.JSONDecodeError, ValueError):
                pass
    return json_like / len(lines) >= threshold


def walk_strings(obj, min_len: int, out: set[str], role: str | None = None,
                  keep_ansi: bool = False, keep_log_dumps: bool = False,
                  keep_system: bool = False, keep_entropy: bool = False) -> None:
    if isinstance(obj, str):
        if len(obj) >= min_len:
            if not keep_system and role == "system":
                return
            if not keep_ansi and has_ansi_escapes(obj):
                return
            if not keep_log_dumps and is_structured_log_dump(obj):
                return
            if not keep_entropy and is_bare_entropy(obj):
                return
            out.add(obj)
    elif isinstance(obj, dict):
        child_role = obj.get("role", role) if isinstance(obj.get("role"), str) else role
        for v in obj.values():
            walk_strings(v, min_len, out, role=child_role, keep_ansi=keep_ansi,
                         keep_log_dumps=keep_log_dumps, keep_system=keep_system,
                         keep_entropy=keep_entropy)
    elif isinstance(obj, list):
        for v in obj:
            walk_strings(v, min_len, out, role=role, keep_ansi=keep_ansi,
                         keep_log_dumps=keep_log_dumps, keep_system=keep_system,
                         keep_entropy=keep_entropy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs_dir", type=Path, help="Directory of prompt-logger *.json files")
    parser.add_argument("output", type=Path, help="Output corpus text file")
    parser.add_argument("--min-len", type=int, default=20, help="Minimum string length to keep (default: 20)")
    parser.add_argument("--force", action="store_true", help="Overwrite output without prompting")
    parser.add_argument("--keep-ansi", action="store_true",
                         help="Keep strings containing ANSI escape sequences (default: drop)")
    parser.add_argument("--keep-log-dumps", action="store_true",
                         help="Keep strings that are mostly JSON-Lines log dumps (default: drop)")
    parser.add_argument("--keep-system", action="store_true",
                         help="Keep system-role message content (default: drop)")
    parser.add_argument("--keep-entropy", action="store_true",
                         help="Keep strings that are only a bare session id/timestamp/UUID/hash "
                              "(default: drop)")
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        print(f"Output {args.output} already exists. Use --force to overwrite.")
        sys.exit(1)

    files = sorted(args.logs_dir.glob("*.json"))
    print(f"Scanning {len(files)} log files ...")

    unique: set[str] = set()
    errors = 0
    for i, f in enumerate(files):
        try:
            data = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            errors += 1
            continue
        walk_strings(data, args.min_len, unique, keep_ansi=args.keep_ansi,
                     keep_log_dumps=args.keep_log_dumps, keep_system=args.keep_system,
                     keep_entropy=args.keep_entropy)
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{len(files)} files, {len(unique)} unique strings so far")

    if errors:
        print(f"Skipped {errors} unparseable file(s)")

    with open(args.output, 'w') as out:
        for s in unique:
            out.write(s)
            out.write("\n\n")

    total_chars = sum(len(s) for s in unique)
    print(f"\n{len(unique)} unique strings, {total_chars/1e6:.1f}M chars -> {args.output}")


if __name__ == '__main__':
    main()

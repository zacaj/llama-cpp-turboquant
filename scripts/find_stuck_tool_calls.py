#!/usr/bin/env python3
"""Find where a model re-issues the same tool call, and at what context depth.

This targets a failure that perplexity and copy mass both miss. Observed shape: the model's
reasoning correctly states what to change ("I keep omitting the status field"), and the tool call
it then emits still matches the *key set of the previous tool calls in context* rather than the
stated intent. It is copy mode acting on structure instead of on verbatim text.

Why the usual metrics are blind to it:
  - teacher-forced NLL scores the wrong-but-consistent JSON as highly probable, so the failure
    lowers perplexity rather than raising it
  - copy mass sees high copy_near, but high copy_near is normal for JSON tool calls
  - loop detectors see nothing, because the surrounding text varies and the model escapes

What is detectable is the behavioural trace: the same call, repeated, across consecutive turns.
A run of those is strong evidence the new reasoning did not reach the generated call.

Matching is deliberately strict. Requiring only the same tool and key set flags ~1200 runs in this
corpus, almost all Bash legitimately running different commands. Requiring the *values* to mostly
match as well is what separates "called the same tool again" from "re-issued the same call".

Rates are reported per tool call rather than per token, since tool-call density varies with
position and an unnormalised count would mostly track that.

Usage:
  scripts/find_stuck_tool_calls.py data/corpus/sessions --bin 16384
"""

from __future__ import annotations

import os
import sys
import json
import bisect
import argparse
import collections
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_session_corpus import render_spans  # noqa: E402
from tag_token_blocks import tokenize_pieces  # noqa: E402

DEFAULT_MODEL = "/models/Qwen3.6-35B-A3B-Claude-Opus-Distilled-MTP-UD-IQ3_XXS.gguf"
IMAGE = "llama-cpp-turboquant-llama-cpp:latest"


def value_overlap(a, b):
    """Fraction of keys whose values match exactly, over the union of keys."""
    keys = set(a) | set(b)
    if not keys:
        return 1.0
    same = sum(1 for k in keys if k in a and k in b and a[k] == b[k])
    return same / len(keys)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", type=Path)
    ap.add_argument("--bin", type=int, default=16384, help="Position bin width")
    ap.add_argument("--min-run", type=int, default=3,
                    help="Consecutive repeats to count as stuck (default: %(default)s)")
    ap.add_argument("--min-overlap", type=float, default=0.6,
                    help="Value-overlap threshold between consecutive calls (default: %(default)s)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--models-dir", default="/mnt/llm/llama.cpp/models")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--show", type=int, default=8, help="Example runs to print")
    args = ap.parse_args()

    tok_argv = ["docker", "run", "--rm", "-i", "--gpus", "all",
                "-v", f"{Path(args.models_dir).resolve()}:/models",
                "--entrypoint", "/app/llama-tokenize", IMAGE,
                "-m", args.model, "--stdin", "--log-disable", "--no-escape"]

    files = sorted(args.sessions.glob("*.json"))
    if args.limit:
        files = files[:args.limit]

    calls_per_bin = collections.Counter()
    stuck_per_bin = collections.Counter()
    examples = []
    done = 0

    for path in files:
        name = path.stem
        payload = json.loads(path.read_text(encoding="utf-8"))
        text, spans = render_spans(payload.get("messages", []))

        res, err = tokenize_pieces(tok_argv, text)
        if res is None:
            print(f"  !! {name}: {err}", file=sys.stderr)
            continue
        _ids, pieces = res
        raw = text.encode("utf-8")
        if b"".join(pieces) != raw:
            print(f"  !! {name}: pieces do not reconstruct the text", file=sys.stderr)
            continue

        # byte offset of each token boundary, so a block's byte offset maps to a token index
        off = [0]
        for p in pieces:
            off.append(off[-1] + len(p))

        # byte offset of each span, in the same order render_spans produced them
        bpos = 0
        span_bytes = []
        for s, e, kind in spans:
            n = len(text[s:e].encode("utf-8"))
            span_bytes.append((bpos, kind))
            bpos += n

        # walk blocks in render order, pairing tool_use blocks with their token position
        calls = []
        si = 0
        for m in payload.get("messages", []):
            role = m.get("role", "?")
            content = m.get("content")
            si += 1  # header span
            if isinstance(content, list):
                for j, b in enumerate(content):
                    if j:
                        si += 1  # inter-block separator span
                    if si < len(span_bytes) and isinstance(b, dict) and b.get("type") == "tool_use":
                        inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                        tpos = bisect.bisect_right(off, span_bytes[si][0]) - 1
                        calls.append((tpos, b.get("name"), tuple(sorted(inp.keys())), inp))
                    si += 1
            else:
                si += 1

        for c in calls:
            calls_per_bin[c[0] // args.bin] += 1

        run = []
        def flush(run):
            if len(run) >= args.min_run:
                stuck_per_bin[run[0][0] // args.bin] += 1
                examples.append((name, run[0][0], run[0][1], len(run), run[0][2]))
        for c in calls:
            # match on tool name plus value overlap, NOT on an identical key set. the canonical
            # observed case alternates between {taskId,activeForm,description,subject} and
            # {taskId,activeForm,description}, so requiring identical keys fragments exactly the
            # runs this is meant to find. value_overlap is union-based, so a dropped key costs
            # similarity without breaking the chain.
            if (run and c[1] == run[-1][1]
                    and value_overlap(c[3], run[-1][3]) >= args.min_overlap):
                run.append(c)
            else:
                flush(run)
                run = [c]
        flush(run)
        done += 1
        print(f"\r  scanned {done}/{len(files)}", end="", file=sys.stderr, flush=True)

    print("\r" + " " * 40 + "\r", end="", file=sys.stderr)
    print(f"segments: {done}   stuck runs: {sum(stuck_per_bin.values())}   "
          f"tool calls: {sum(calls_per_bin.values())}\n")

    print(f"{'pos':>9} {'calls':>8} {'stuck':>7} {'per 1k calls':>13}")
    for b in sorted(calls_per_bin):
        c = calls_per_bin[b]
        s = stuck_per_bin.get(b, 0)
        print(f"{b * args.bin:>9,} {c:>8,} {s:>7} {1000.0 * s / c if c else 0:>13.1f}")

    if examples:
        print("\nlongest runs:")
        for e in sorted(examples, key=lambda e: -e[3])[:args.show]:
            print(f"  {e[0][:30]:30} tok={e[1]:>7,} {e[2]:<12} n={e[3]:<3} "
                  f"keys={','.join(e[4])[:44]}")


if __name__ == "__main__":
    main()

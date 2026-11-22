#!/usr/bin/env python3
"""Identical-retry rate: how often a model reissues a tool call that just failed.

This is the sharpest behavioural probe found for the "reasoning does not reach the tool call"
failure, and the only one here with enough events to be worth acting on.

Why conditioning on an error matters. A bare "same call twice" detector cannot tell a stuck model
from legitimate work: re-reading a file at a new offset, or re-running a command after fixing
something, are both normal. An earlier version of this analysis was dominated by exactly that --
file paging accounted for most of its hits. But if a call returned is_error and the model emits a
byte-identical call, there is no reading under which that is correct. False positives collapse.

The residual caveat is transient failures, where retrying unchanged is arguably reasonable (a
server that was not up yet). That inflates the rate for every model equally, so it is a level
offset rather than something that distorts comparisons.

Measured on this corpus: local Qwen traffic reissues an identical failed call on 25.9% of
same-tool retries (36/139), versus 2.3% (13/557) for Claude transcripts. Those are different
tasks and harnesses, so it is not a controlled comparison, but an order of magnitude is not
plausibly task mix.

What makes it useful for quantization work specifically:
  - it needs no GPU, only the tokenizer for position resolution (and not even that with --no-pos)
  - it accumulates passively from prompt-logger traffic, so normal use generates the data
  - it is unambiguous per event, so counts can be compared directly across models

Usage:
  scripts/tool_retry_rate.py /tmp/proxysel2 --no-pos
  scripts/tool_retry_rate.py /tmp/proxysel2 --bin 16384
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


def walk_blocks(messages):
    """Yield ('use', id, name, input, block_index) and ('res', tool_use_id, is_error, None, idx).

    block_index counts spans in render_spans order so a token position can be attached later.
    """
    si = 0
    for m in messages:
        si += 1  # role header span
        content = m.get("content")
        if isinstance(content, list):
            for j, b in enumerate(content):
                if j:
                    si += 1  # inter-block separator span
                if isinstance(b, dict):
                    if b.get("type") == "tool_use":
                        inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                        yield ("use", b.get("id"), b.get("name"), inp, si)
                    elif b.get("type") == "tool_result":
                        yield ("res", b.get("tool_use_id"), bool(b.get("is_error")), None, si)
                si += 1
        else:
            si += 1


def analyse(messages):
    """Return list of (kind, block_index) events, kind in {'retry','identical'}."""
    byid = {}
    events = []
    pending = None
    for kind, a, b, c, si in walk_blocks(messages):
        if kind == "use":
            byid[a] = (b, c)
            if pending and b == pending[0]:
                events.append(("identical" if c == pending[1] else "retry", si))
            pending = None
        else:
            # a failed result arms the next call of the same tool as a retry candidate
            pending = byid.get(a) if b else None
    return events


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="Directory of prompt-log / segment .json files")
    ap.add_argument("--bin", type=int, default=16384, help="Position bin width")
    ap.add_argument("--no-pos", action="store_true",
                    help="Skip tokenization and report only the pooled rate (fast)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--models-dir", default="/mnt/llm/llama.cpp/models")
    args = ap.parse_args()

    tok_argv = ["docker", "run", "--rm", "-i", "--gpus", "all",
                "-v", f"{Path(args.models_dir).resolve()}:/models",
                "--entrypoint", "/app/llama-tokenize", IMAGE,
                "-m", args.model, "--stdin", "--log-disable", "--no-escape"]

    files = sorted(args.source.glob("*.json"))
    retries = collections.Counter()
    identical = collections.Counter()
    tot_r = tot_i = 0
    done = 0

    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        messages = payload.get("messages") or []
        events = analyse(messages)
        if not events:
            continue
        tot_r += len(events)
        tot_i += sum(1 for k, _ in events if k == "identical")

        if args.no_pos:
            continue

        text, spans = render_spans(messages)
        res, err = tokenize_pieces(tok_argv, text)
        if res is None:
            print(f"  !! {path.stem}: {err}", file=sys.stderr)
            continue
        _ids, pieces = res
        if b"".join(pieces) != text.encode("utf-8"):
            print(f"  !! {path.stem}: pieces do not reconstruct the text", file=sys.stderr)
            continue
        off = [0]
        for p in pieces:
            off.append(off[-1] + len(p))
        bpos = 0
        span_bytes = []
        for s, e, _k in spans:
            span_bytes.append(bpos)
            bpos += len(text[s:e].encode("utf-8"))

        for kind, si in events:
            if si >= len(span_bytes):
                continue
            b = (bisect.bisect_right(off, span_bytes[si]) - 1) // args.bin
            retries[b] += 1
            if kind == "identical":
                identical[b] += 1
        done += 1
        print(f"\r  scanned {done}/{len(files)}", end="", file=sys.stderr, flush=True)

    print("\r" + " " * 40 + "\r", end="", file=sys.stderr)
    print(f"same-tool retries after an error: {tot_r}   identical: {tot_i} "
          f"({100.0 * tot_i / max(tot_r, 1):.1f}%)")

    if retries:
        print(f"\n{'pos':>9} {'retries':>8} {'identical':>10} {'rate %':>8}")
        for b in sorted(retries):
            r = retries[b]
            i = identical.get(b, 0)
            print(f"{b * args.bin:>9,} {r:>8} {i:>10} {100.0 * i / r:>8.1f}")


if __name__ == "__main__":
    main()

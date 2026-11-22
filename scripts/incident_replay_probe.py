#!/usr/bin/env python3
"""Replay the exact context that preceded the observed escape-collision corruption
(data/logs/prompts/20260817_194601_451084.json, message index 1) many times, and scan
every generated tool-call argument for a raw C0 control byte landing right after a
backslash -- the corruption signature from that incident.

Unlike scripts/winpath_corruption_probe.py (a short synthetic single-turn "copy this path"
prompt), this resends the model's REAL prior context: system prompt, tool definitions, and
the first user turn from the incident log, then resamples what the model does next N times.
This controls for context length/complexity as a confound -- the incident happened ~150K
chars into a real agentic session, not a fresh short prompt, and it's possible the failure
mode only shows up (or shows up at a much higher rate) under that kind of loaded context.

Talks to /v1/messages (Anthropic-compat, matches the log's own shape byte-for-byte) rather
than /v1/chat/completions, so per-request min_p is NOT controllable here (see
server-chat.cpp's passthrough whitelist) -- this script only varies temperature/top_p/top_k,
which ARE forwarded. Use scripts/winpath_corruption_probe.py for a min_p-controlled sweep.

Usage:
  python3 scripts/incident_replay_probe.py --trials 30 --prefix /tmp/incident_prefix.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
import urllib.error

SERVER = "http://localhost:3003/v1/messages"

CTRL_AFTER_BACKSLASH_RE = re.compile(r"\\[\x00-\x1f]")


def call_server(body: dict, timeout: float = 300.0) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(SERVER, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def scan_tool_uses(resp: dict) -> list[dict]:
    """Return every string-valued tool_use input field, flattened."""
    out = []
    for block in resp.get("content", []):
        if block.get("type") == "tool_use":
            for k, v in (block.get("input") or {}).items():
                if isinstance(v, str):
                    out.append({"tool": block.get("name"), "field": k, "value": v})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", type=str, required=True, help="JSON file with system/tools/messages prefix")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=None,
                         help="omit to use the server's own CLI-default sampler (no override sent)")
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--tool-choice", type=str, default=None, choices=["auto", "any"],
                         help="Anthropic tool_choice.type -- 'any' forces the grammar active "
                              "from token 0 (bypasses the lazy/reasoning-budget gate); omit for auto")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    prefix = json.load(open(args.prefix))

    n_corrupt = 0
    n_clean = 0
    n_no_fields = 0
    n_error = 0
    corrupt_examples = []
    all_field_counts = []

    for i in range(args.trials):
        body = dict(prefix)
        body["stream"] = False
        if args.temperature is not None:
            body["temperature"] = args.temperature
        if args.top_p is not None:
            body["top_p"] = args.top_p
        if args.top_k is not None:
            body["top_k"] = args.top_k
        if args.tool_choice is not None:
            body["tool_choice"] = {"type": args.tool_choice}
        t0 = time.time()
        try:
            resp = call_server(body)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            n_error += 1
            print(f"  [{i+1}/{args.trials}] ERROR: {e}", file=sys.stderr)
            continue
        dt = time.time() - t0
        fields = scan_tool_uses(resp)
        all_field_counts.append(len(fields))
        found_corrupt = False
        for f in fields:
            if CTRL_AFTER_BACKSLASH_RE.search(f["value"]):
                found_corrupt = True
                if len(corrupt_examples) < 10:
                    corrupt_examples.append({"trial": i, "tool": f["tool"], "field": f["field"], "value": f["value"]})
        if found_corrupt:
            n_corrupt += 1
        else:
            n_clean += 1
        print(f"  [{i+1}/{args.trials}] fields_scanned={len(fields)} corrupt={found_corrupt} "
              f"clean_so_far={n_clean} corrupt_so_far={n_corrupt} ({dt:.1f}s)", file=sys.stderr)

    print("\n=== SUMMARY ===")
    print(f"trials={args.trials}  clean={n_clean}  corrupt={n_corrupt}  errors={n_error}")
    print(f"temperature={args.temperature} top_p={args.top_p} top_k={args.top_k}")
    print(f"avg string fields scanned per trial: {sum(all_field_counts)/max(1,len(all_field_counts)):.1f}")

    if corrupt_examples:
        print("\n--- corruption examples ---")
        for ex in corrupt_examples:
            print(f"  trial={ex['trial']} tool={ex['tool']} field={ex['field']}")
            print(f"    value: {ex['value']!r}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({
                "trials": args.trials, "clean": n_clean, "corrupt": n_corrupt, "errors": n_error,
                "sampler": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k},
                "examples": corrupt_examples,
            }, f, indent=2)
        print(f"\nFull results: {args.out}")


if __name__ == "__main__":
    main()

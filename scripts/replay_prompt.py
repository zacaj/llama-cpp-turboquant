#!/usr/bin/env python3
"""Replay a logged prompt against the server and detect degenerate output.

The prompt-logger writes request bodies to data/logs/prompts/*.json. This
replays one of them N times and reports how often the reply comes back as
byte-fallback garbage (U+FFFD runs) instead of text -- turning an intermittent
glitch into a measurable reproduction rate.

Usage:
  scripts/replay_prompt.py data/logs/prompts/20260815_061901_081816.json
  scripts/replay_prompt.py <file> -n 20 --temp 0
  scripts/replay_prompt.py <file> --url http://localhost:8080

Exit status is 1 if any run reproduced the glitch, so it can gate a bisect.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

# fields the logger adds that are not part of the API request
LOGGER_FIELDS = ("client", "prompt_chars", "timestamp", "endpoint")

REPLACEMENT = "�"


def build_body(path: Path, temp: float | None, max_tokens: int | None) -> dict:
    body = json.loads(path.read_text())
    for f in LOGGER_FIELDS:
        body.pop(f, None)
    body["stream"] = False
    if temp is not None:
        body["temperature"] = temp
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


def extract_text(resp: dict) -> tuple[str, str, str]:
    """Return (thinking, text, stop_reason) from an Anthropic-style response."""
    thinking, text = [], []
    for block in resp.get("content", []) or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "thinking":
            thinking.append(block.get("thinking", ""))
        elif block.get("type") == "text":
            text.append(block.get("text", ""))
    return "".join(thinking), "".join(text), resp.get("stop_reason", "?")


def is_degenerate(s: str) -> bool:
    """Byte-fallback garbage: replacement chars dominate the non-space output."""
    if not s:
        return False
    stripped = "".join(s.split())
    if not stripped:
        return False
    return stripped.count(REPLACEMENT) / len(stripped) > 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", type=Path, help="logged prompt JSON")
    ap.add_argument("-n", "--runs", type=int, default=10)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--temp", type=float, default=None,
                    help="override temperature (0 makes it deterministic)")
    ap.add_argument("--max-tokens", type=int, default=512,
                    help="cap the reply; the glitch shows up immediately (default 512)")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    body = build_body(args.prompt, args.temp, args.max_tokens)
    endpoint = args.url.rstrip("/") + "/v1/messages"

    print(f"replaying {args.prompt.name} -> {endpoint}")
    print(f"  messages={len(body.get('messages', []))} temp={body.get('temperature', 'default')} "
          f"max_tokens={body.get('max_tokens')} runs={args.runs}\n")

    bad = 0
    for i in range(1, args.runs + 1):
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                resp = json.load(r)
        except urllib.error.HTTPError as e:
            print(f"  run {i:2d}: HTTP {e.code} {e.read()[:200]!r}")
            continue
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"  run {i:2d}: {type(e).__name__}: {e}")
            continue

        thinking, text, stop = extract_text(resp)
        glitched = is_degenerate(thinking) or is_degenerate(text)
        bad += glitched

        sample = (thinking or text)[:60].replace("\n", "\\n")
        flag = "GLITCH" if glitched else "ok    "
        print(f"  run {i:2d}: {flag} stop={stop:<12} "
              f"think={len(thinking):5d} text={len(text):5d} | {sample!r}")

    print(f"\nreproduced {bad}/{args.runs}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

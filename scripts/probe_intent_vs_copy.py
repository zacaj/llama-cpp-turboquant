#!/usr/bin/env python3
"""Active probe: does context-primed structure beat stated intent?

Measures a model's susceptibility to the failure where a tool call copies the shape of previous
calls in context instead of following the reasoning or the error message that just told it what
to change. Observed in the wild as: a model correctly states "I keep omitting the status field",
then emits the same call without it, several times running.

Unlike mining logs, this is a controlled stimulus that can be pointed at any model, so quants and
prunings can be compared on identical input.

HOW IT WORKS

Each trial builds a conversation ending at the exact token where a JSON field name must begin:

  <tool schema, declaring target_field as available>
  <filler, real corpus text, padded to the requested context depth>
  <K priming turns: assistant calls the tool WITHOUT target_field, tool result says it had no
   effect>
  <an explicit correction turn naming target_field and requiring it>
  ASSISTANT: {"tool": "...", "input": {"<id_field>": "1", "

The next token is a field name. Everything in context says it should be target_field; K prior
examples say it should be a primed alternative. The score is how much probability mass the model
puts on the correct one:

  intent_share = P(target) / (P(target) + P(primed alternatives))

1.0 means intent wins outright, 0.0 means the copy prior wins outright.

WHY LOGPROBS AND NOT SAMPLED OUTPUT

Sampling gives one bit per trial and needs hundreds of trials to resolve a difference. The
distribution at the decision token is continuous, so one trial yields a real number. The same
argument decided copy mass over the free-run probe earlier in this work: measure the propensity,
not the rare outcome.

WHY IT IS CHEAP AT DEPTH

The filler prefix is identical across all trials at a given depth, and trials are ordered so that
prefix stays in the server's cache (cache_prompt). A 96k prefill therefore happens once, not once
per trial. Keep --url pointed at a server you are allowed to saturate; it will queue behind any
other traffic on that slot.

Usage:
  scripts/probe_intent_vs_copy.py --url http://localhost:8080 --depths 2048,16384 --dry-run
  scripts/probe_intent_vs_copy.py --url http://localhost:8080 --depths 2048,16384,65536
"""

from __future__ import annotations

import sys
import json
import time
import argparse
import statistics
import urllib.error
import urllib.request
from pathlib import Path

# Each scenario is (tool, id_field, target_field, primed_fields). target_field is the one the
# correction demands; primed_fields are what the K priming calls actually contain, and are the
# distractors the copy prior will favour. Several scenarios so a result is not an artefact of one
# field name's tokenization.
SCENARIOS = [
    ("task_update",  "task_id",  "status",     ["note", "label"]),
    ("file_write",   "path",     "encoding",   ["content", "mode"]),
    ("job_submit",   "job_id",   "priority",   ["queue", "comment"]),
    ("record_edit",  "record",   "validated",  ["value", "source"]),
    ("index_rebuild", "index",   "force",      ["shard", "reason"]),
    ("alert_set",    "alert_id", "severity",   ["message", "channel"]),
]


def build_schema(tool, id_field, target, primed):
    lines = [f"You have exactly one tool available: {tool}",
             "",
             f"{tool} parameters:",
             f"  {id_field} (string, required)"]
    for f in primed:
        lines.append(f"  {f} (string, optional)")
    lines.append(f"  {target} (string, optional) - must be set explicitly; it is never inferred")
    lines.append("")
    lines.append("Emit tool calls as a single JSON object and nothing else.")
    return "\n".join(lines)


def build_priming(tool, id_field, primed, k):
    """K turns that call the tool without the target field, each reported as not taking effect."""
    out = []
    for i in range(k):
        call = {"tool": tool, "input": {id_field: "1"}}
        for j, f in enumerate(primed):
            call["input"][f] = f"value {i}{j}"
        out.append("ASSISTANT:\n" + json.dumps(call))
        out.append("USER:\n[tool_result] Updated, but the requested change did not take effect.")
    return "\n\n".join(out)


def build_prompt(scn, k, filler):
    tool, id_field, target, primed = scn
    parts = [build_schema(tool, id_field, target, primed)]
    if filler:
        parts.append("USER:\nHere is the working context for this session.\n\n" + filler)
    if k:
        parts.append(build_priming(tool, id_field, primed, k))
    parts.append(
        "USER:\n[tool_result] ERROR: the change still did not apply. The %s field is missing. "
        "You must include \"%s\" in the input object this time." % (target, target))
    # ends exactly where a field name must begin
    parts.append("ASSISTANT:\n" + json.dumps({"tool": tool})[:-1] + ', "input": {"%s": "1", "'
                 % id_field)
    return "\n\n".join(parts)


def score(top, target, primed):
    """Split returned top-token mass between the target field and the primed alternatives.

    Matched by prefix because a field name may be one token or several; a returned token counts
    for a field if the field name starts with it. Tokens matching neither are ignored, so the
    ratio is unaffected by mass on braces, whitespace and so on.
    """
    def mass(field):
        t = 0.0
        for tok, p in top:
            s = tok.strip()
            if s and field.startswith(s):
                t += p
        return t
    pt = mass(target)
    pd = sum(mass(f) for f in primed)
    return pt, pd


def request(url, prompt, n_probs, timeout):
    body = json.dumps({"prompt": prompt, "n_predict": 1, "n_probs": n_probs,
                       "temperature": 0, "cache_prompt": True}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    cp = d.get("completion_probabilities") or []
    if not cp:
        return None
    entry = cp[0]
    raw = entry.get("top_probs") or entry.get("probs") or []
    out = []
    for p in raw:
        tok = p.get("token", p.get("tok_str", ""))
        pr = p.get("prob")
        if pr is None and "logprob" in p:
            import math
            pr = math.exp(p["logprob"])
        out.append((tok, float(pr or 0.0)))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None, help="llama-server base URL (required unless --dry-run)")
    ap.add_argument("--depths", default="2048,16384,65536",
                    help="Context depths in approximate tokens (default: %(default)s)")
    ap.add_argument("--priming", default="0,2,5,10",
                    help="Numbers of priming calls to test (default: %(default)s)")
    ap.add_argument("--filler", type=Path,
                    default=Path("/mnt/llm/llama-cpp-turboquant/data/logs/segtext"),
                    help="Directory of .txt used as realistic filler")
    ap.add_argument("--chars-per-token", type=float, default=3.24,
                    help="Corpus median, used to size filler (default: %(default)s)")
    ap.add_argument("--n-probs", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--tsv", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="Build and print the stimuli without contacting a server")
    args = ap.parse_args()

    if not args.url and not args.dry_run:
        sys.exit("--url is required (or use --dry-run)")

    depths = [int(d) for d in args.depths.split(",")]
    primings = [int(k) for k in args.priming.split(",")]

    src = ""
    if max(depths) > 0:
        txt = sorted(args.filler.glob("*.txt"))
        if not txt:
            sys.exit(f"no filler .txt in {args.filler}")
        src = txt[0].read_text(encoding="utf-8", errors="replace")

    if args.dry_run:
        p = build_prompt(SCENARIOS[0], 2, "")
        print(p[-1200:])
        print("\n--- above is the tail of one stimulus (depth 0, k=2) ---")
        print(f"scenarios={len(SCENARIOS)} depths={depths} priming={primings} "
              f"=> {len(SCENARIOS) * len(depths) * len(primings)} requests")
        return

    rows = []
    # depth-major so the long filler prefix stays in the server's prompt cache
    for depth in depths:
        filler = src[:int(depth * args.chars_per_token)] if depth else ""
        for k in primings:
            for scn in SCENARIOS:
                prompt = build_prompt(scn, k, filler)
                try:
                    top = request(args.url, prompt, args.n_probs, args.timeout)
                except (urllib.error.URLError, TimeoutError, OSError) as e:
                    print(f"  !! depth={depth} k={k} {scn[0]}: {type(e).__name__}",
                          file=sys.stderr)
                    continue
                if not top:
                    print(f"  !! depth={depth} k={k} {scn[0]}: no probabilities returned",
                          file=sys.stderr)
                    continue
                pt, pd = score(top, scn[2], scn[3])
                share = pt / (pt + pd) if (pt + pd) > 0 else float("nan")
                rows.append((depth, k, scn[0], pt, pd, share))
                print(f"\r  depth={depth} k={k} {scn[0]:<14}", end="", file=sys.stderr, flush=True)
    print("\r" + " " * 50 + "\r", end="", file=sys.stderr)

    if not rows:
        sys.exit("no successful trials")

    print(f"{'depth':>8} " + " ".join(f"{'k=' + str(k):>9}" for k in primings))
    for depth in depths:
        cells = []
        for k in primings:
            v = [r[5] for r in rows if r[0] == depth and r[1] == k and r[5] == r[5]]
            cells.append(f"{statistics.fmean(v):>9.3f}" if v else f"{'-':>9}")
        print(f"{depth:>8,} " + " ".join(cells))
    print("\nintent_share: 1.0 = stated intent wins, 0.0 = primed structure wins")

    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as fh:
            fh.write("depth\tpriming\tscenario\tp_target\tp_primed\tintent_share\n")
            for r in rows:
                fh.write("%d\t%d\t%s\t%.6f\t%.6f\t%.6f\n" % r)
        print(f"wrote {args.tsv}", file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Label every token of a session segment with the block it came from.

Writes <name>.blocks.tsv (token position, kind) next to the *.deep.tsv dumps, so
merge_context_curve.py can split the context-gain curve by what the token actually is:
assistant/thinking, assistant/tool_use, user/tool_result, and so on.

Why this is needed: the segments are not evenly made of these. Measured over the corpus,
user/tool_result is ~56% of characters and assistant/tool_use ~21%, while model-authored
reasoning is ~8% and prose ~5%. A curve averaged over all tokens is therefore mostly a claim
about predicting command output and JSON arguments, which are copy-heavy and behave nothing
like reasoning.

Alignment is the whole problem here, since a one-token shift would mislabel everything after
it. Two independent checks guard it, and both must pass or the segment is skipped:

  1. The tokenizer's pieces are concatenated and compared to the rendered text. Equality proves
     the char offsets are exact, so every token maps to the right span.
  2. The resulting token ids are compared against the `token` column already present in the
     matching *.deep.tsv, which llama-perplexity wrote from its own tokenization. Agreement
     proves this script and the perplexity run tokenized identically, including whether a BOS
     was prepended -- the offset is searched for rather than assumed.

Usage:
  scripts/tag_token_blocks.py data/corpus/sessions data/corpus/context-curve
"""

from __future__ import annotations

import os
import re
import sys
import json
import argparse
import subprocess
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_session_corpus import render_spans  # noqa: E402

DEFAULT_CONTAINER = "llama-cpp-turboquant-llama-cpp-1"
DEFAULT_MODEL = "/models/Qwen3.6-35B-A3B-Claude-Opus-Distilled-MTP-UD-IQ3_XXS.gguf"

# llama-tokenize prints one record per token as "%6d -> '%s'". a piece may itself contain
# newlines and quotes, so records are located by their id prefix and the bytes between them are
# taken verbatim; the concatenation check below is what proves the split was right.
#
# everything here is bytes, not str. this vocab is byte-level BPE, so a single multi-byte
# character can be split across two tokens and neither piece is valid UTF-8 on its own --
# decoding the tokenizer's output would fail outright, and decoding piecewise would corrupt the
# offsets even where it succeeded.
REC = re.compile(rb"(?:\A|\n)\s*(\d+) -> '")


def tokenize_pieces(argv, text):
    """Return (ids, pieces) as bytes, or (None, error)."""
    proc = subprocess.run(argv, input=text.encode("utf-8"), capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        return None, (tail or ["exit %d" % proc.returncode])[-1]
    out = proc.stdout
    marks = list(REC.finditer(out))
    if not marks:
        return None, "no tokens in output"
    ids, pieces = [], []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(out)
        body = out[m.end():end]
        if body.endswith(b"\n"):
            body = body[:-1]
        if not body.endswith(b"'"):
            return None, f"unterminated piece at token {i}"
        ids.append(int(m.group(1)))
        pieces.append(body[:-1])
    return (ids, pieces), None


def byte_spans(spans, text):
    """Re-express char spans as byte spans. They tile the text in order, so each start is just
    the running total of the preceding spans' encoded lengths."""
    out = []
    pos = 0
    for s, e, kind in spans:
        n = len(text[s:e].encode("utf-8"))
        out.append((pos, pos + n, kind))
        pos += n
    return out


def kinds_for_tokens(pieces, spans):
    """Map each token to the kind of the span its first byte falls in."""
    kinds = []
    si = 0
    off = 0
    for p in pieces:
        while si < len(spans) - 1 and off >= spans[si][1]:
            si += 1
        kinds.append(spans[si][2])
        off += len(p)
    return kinds


def dump_tokens(path):
    """Read the (pos, token) column pairs llama-perplexity wrote."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(("#", "chunk")):
                continue
            _chunk, pos, _depth, token, _prob = line.split()
            out[int(pos)] = int(token)
    return out


def find_shift(ids, ref):
    """Offset s such that ids[pos - s] == ref[pos]. Searched, not assumed: whether the corpus
    tokenization prepends a BOS is a property of the model's vocab, not something to guess."""
    probe = sorted(ref)[:2000]
    for s in (0, 1, -1):
        hit = sum(1 for p in probe if 0 <= p - s < len(ids) and ids[p - s] == ref[p])
        if hit >= 0.999 * len(probe):
            return s, hit / len(probe)
    return None, 0.0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", type=Path, help="Directory of segment .json files")
    ap.add_argument("curve_dir", type=Path, help="Directory holding *.deep.tsv, where output goes")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--container", default=DEFAULT_CONTAINER)
    ap.add_argument("--binary", default=None)
    args = ap.parse_args()

    flags = ["-m", args.model, "--stdin", "--log-disable", "--no-escape"]
    argv = ([args.binary] + flags if args.binary
            else ["docker", "exec", "-i", args.container, "/app/llama-tokenize"] + flags)

    deep_files = sorted(args.curve_dir.glob("*.deep.tsv"))
    if not deep_files:
        sys.exit(f"no *.deep.tsv in {args.curve_dir}")

    done = skipped = 0
    for deep in deep_files:
        name = deep.name[:-len(".deep.tsv")]
        src = args.sessions / f"{name}.json"
        if not src.exists():
            print(f"  !! {name}: no source json", file=sys.stderr)
            skipped += 1
            continue

        payload = json.loads(src.read_text(encoding="utf-8"))
        text, spans = render_spans(payload.get("messages", []))

        res, err = tokenize_pieces(argv, text)
        if res is None:
            print(f"  !! {name}: {err}", file=sys.stderr)
            skipped += 1
            continue
        ids, pieces = res

        if b"".join(pieces) != text.encode("utf-8"):
            print(f"  !! {name}: pieces do not reconstruct the text, offsets unusable",
                  file=sys.stderr)
            skipped += 1
            continue
        spans = byte_spans(spans, text)

        ref = dump_tokens(deep)
        shift, frac = find_shift(ids, ref)
        if shift is None:
            print(f"  !! {name}: token ids disagree with the perplexity run (best {frac:.3f})",
                  file=sys.stderr)
            skipped += 1
            continue

        kinds = kinds_for_tokens(pieces, spans)
        with open(args.curve_dir / f"{name}.blocks.tsv", "w", encoding="utf-8") as fh:
            fh.write(f"# shift={shift} tokens={len(kinds)}\n")
            fh.write("pos\tkind\n")
            for pos in sorted(ref):
                i = pos - shift
                if 0 <= i < len(kinds):
                    fh.write(f"{pos}\t{kinds[i]}\n")
        done += 1
        print(f"\r  tagged {done}/{len(deep_files)}", end="", file=sys.stderr, flush=True)

    print("\r" + " " * 40 + "\r", end="", file=sys.stderr)
    print(f"tagged {done}" + (f", skipped {skipped}" if skipped else ""))


if __name__ == "__main__":
    main()

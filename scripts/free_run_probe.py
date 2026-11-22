#!/usr/bin/env python3
"""Free-running generation probe: does a long context make the model degenerate?

The context-gain curve (ppl-context-curve.sh) is teacher-forced, so it cannot see this. Every
token there is scored given the transcript's real previous tokens, which repairs the trajectory
at every step. Repetition loops are a compounding failure -- they need the model's own output fed
back in -- so a model that would spiral at 80k can still score well teacher-forced. This probe
removes the crutch and lets the model run on its own.

Design mirrors the two-arm structure of the perplexity work, for the same reason: the
continuation point is held fixed and only the amount of preceding context varies.

  deep arm     everything from the start of the session up to point P
  shallow arm  only the last --shallow tokens before P

Both generate from the identical position with the identical seed, so the task, the content and
the sampler are all held constant and any difference in degeneration is attributable to context
depth. Varying P instead would confound depth with whatever the model happens to be doing there.

P is snapped to the start of an assistant block, so the model is always asked to begin a turn
rather than to resume mid-sentence.

Metrics on the generated text (whitespace tokens):
  rep4       % of 4-grams occurring more than once in the generation -- self-repetition
  distinct2  unique 2-grams / total, the usual diversity measure; falls as output degenerates
  copy8      % of generation 8-grams that already appear in the prompt -- verbatim copying
  loop       longest run of an immediately repeating cycle, in tokens; >0 means it is stuck

Usage:
  scripts/free_run_probe.py data/corpus/sessions data/corpus/free-run --depths 8192,32768,98304
"""

from __future__ import annotations

import os
import sys
import json
import shutil
import argparse
import subprocess
import collections
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_session_corpus import render_spans  # noqa: E402
from tag_token_blocks import tokenize_pieces, byte_spans, kinds_for_tokens  # noqa: E402

DEFAULT_CONTAINER = "llama-cpp-turboquant-llama-cpp-1"
DEFAULT_MODEL = "/models/Qwen3.6-35B-A3B-Claude-Opus-Distilled-MTP-UD-IQ3_XXS.gguf"
IMAGE = "llama-cpp-turboquant-llama-cpp:latest"


def ngrams(toks, n):
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def longest_loop(toks, max_period=64):
    """Longest run of an immediately repeating cycle anywhere in the output, in tokens.

    Detects the classic degenerate mode where output falls into a fixed cycle. Reported as the
    run length rather than a boolean so a two-token stutter is distinguishable from a paragraph
    repeating twenty times.

    Scans every position, not just the tail. An earlier tail-only version reported 0 for a
    generation that visibly repeats "- **OS ($3664)** - another kernel routine" dozens of times,
    because the model broke out of the cycle before hitting the token limit. Loops in practice
    are not always terminal.
    """
    best = 0
    for period in range(1, min(max_period, len(toks) // 2) + 1):
        run = 0
        for i in range(period, len(toks)):
            if toks[i] == toks[i - period]:
                run += 1
                if run >= period:
                    best = max(best, run + period)
            else:
                run = 0
    return best


def metrics(gen_text, prompt_text):
    toks = gen_text.split()
    out = {"gen_tokens": len(toks)}
    if len(toks) < 10:
        return {**out, "rep4": 0.0, "distinct2": 0.0, "copy8": 0.0, "loop": 0}

    g4 = ngrams(toks, 4)
    counts = collections.Counter(g4)
    out["rep4"] = 100.0 * sum(c for g, c in counts.items() if c > 1) / max(1, len(g4))

    g2 = ngrams(toks, 2)
    out["distinct2"] = len(set(g2)) / max(1, len(g2))

    # only the prompt tail can realistically be copied, and hashing the whole 96k prompt for every
    # run is wasteful; 200k chars covers far more than any plausible copy source
    ptoks = prompt_text[-200_000:].split()
    pset = set(ngrams(ptoks, 8))
    g8 = ngrams(toks, 8)
    out["copy8"] = 100.0 * sum(1 for g in g8 if g in pset) / max(1, len(g8))

    out["loop"] = longest_loop(toks)
    return out


def write_results(args, rows):
    if not rows:
        sys.exit("no successful runs")
    cols = ["segment", "depth", "arm", "ctx_tokens", "gen_tokens",
            "rep4", "distinct2", "copy8", "loop"]
    with open(args.out_dir / "results.tsv", "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    print(f"\nwrote {args.out_dir / 'results.tsv'} ({len(rows)} runs)")


def run_generation(args, prompt_path, n_ctx):
    """Run llama-cli on a prompt file and return only the generated text."""
    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{args.models_dir}:/models",
        "-v", f"{prompt_path.parent}:/prompts",
        # llama-completion, not llama-cli: this fork split raw completion into its own binary and
        # llama-cli rejects -no-cnv outright, printing its banner to stdout instead of generating
        "--entrypoint", "/app/llama-completion", IMAGE,
        "-m", args.model, "-f", f"/prompts/{prompt_path.name}",
        "-n", str(args.predict), "-c", str(n_ctx), "-b", "2048",
        "--seed", str(args.seed), "--temp", str(args.temp), "--top-p", str(args.top_p),
        "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        # no --log-disable: llama-completion emits the generated text through the log system, so
        # disabling logs yields a successful run with zero output. logs go to stderr regardless.
        "--no-display-prompt", "--no-warmup", "--no-escape", "--simple-io",
    ]
    if args.extra:
        cmd += args.extra.split()
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        return None, (tail or ["exit %d" % proc.returncode])[-1]
    return proc.stdout.decode("utf-8", "replace"), None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", type=Path, help="Directory of segment .json files")
    ap.add_argument("out_dir", type=Path, help="Where prompts, generations and results.tsv go")
    ap.add_argument("--depths", default="8192,32768,98304",
                    help="Comma-separated deep-arm context depths (default: %(default)s)")
    ap.add_argument("--shallow", type=int, default=4096,
                    help="Shallow arm context, tokens (default: %(default)s)")
    ap.add_argument("--predict", type=int, default=512, help="Tokens to generate")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="Only probe this many segments")
    ap.add_argument("--names", type=Path, default=None,
                    help="File of segment stems, one per line, to restrict to. Use the same "
                         "density-filtered selection as the perplexity run rather than whatever "
                         "sorts first, or the two results are not about the same corpus")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--container", default=DEFAULT_CONTAINER)
    ap.add_argument("--models-dir", default="/mnt/llm/llama.cpp/models")
    ap.add_argument("--extra", default=None, help="Extra llama-cli flags, e.g. '--n-cpu-moe 99'")
    ap.add_argument("--rescore", action="store_true",
                    help="Recompute results.tsv from the saved *.gen.txt/*.prompt.txt in out_dir "
                         "without running the model. Metric definitions get revised more often "
                         "than generations need regenerating, and these cost GPU-hours")
    args = ap.parse_args()

    if not shutil.which("docker"):
        sys.exit("docker not found")

    depths = [int(d) for d in args.depths.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # docker -v rejects a relative source as an invalid volume name
    args.out_dir = args.out_dir.resolve()
    args.models_dir = str(Path(args.models_dir).resolve())

    # a fresh container from the image, not docker exec into the running service: this probe
    # normally runs with that service stopped so it can have the GPU, and llama-tokenize is
    # vocab_only anyway, so there is nothing to gain by reusing a loaded process
    # --gpus all is still required: llama-tokenize allocates no weights, but the binary links
    # libcuda and will not start without it
    tok_argv = ["docker", "run", "--rm", "-i", "--gpus", "all",
                "-v", f"{args.models_dir}:/models",
                "--entrypoint", "/app/llama-tokenize", IMAGE,
                "-m", args.model, "--stdin", "--log-disable", "--no-escape"]

    if args.rescore:
        rows = []
        for gen_path in sorted(args.out_dir.glob("*.gen.txt")):
            stem = gen_path.name[:-len(".gen.txt")]
            ppath = args.out_dir / f"{stem}.prompt.txt"
            if not ppath.exists():
                print(f"  !! {stem}: no saved prompt, skipping", file=sys.stderr)
                continue
            name, dpart, arm = stem.rsplit(".", 2)
            prompt = ppath.read_text(encoding="utf-8")
            m = metrics(gen_path.read_text(encoding="utf-8"), prompt)
            m.update(segment=name, depth=int(dpart[1:]), arm=arm, ctx_tokens=0)
            rows.append(m)
        write_results(args, rows)
        return

    files = sorted(args.sessions.glob("*.json"))
    if args.names:
        want = {l.strip() for l in args.names.read_text().splitlines() if l.strip()}
        want = {w[:-5] if w.endswith(".json") else w[:-4] if w.endswith(".txt") else w
                for w in want}
        files = [f for f in files if f.stem in want]
        if not files:
            sys.exit(f"none of the {len(want)} requested names matched files in {args.sessions}")
    if args.limit:
        files = files[:args.limit]

    rows = []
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

        # byte offset of every token boundary, so a prompt can be cut without splitting a token
        off = [0]
        for p in pieces:
            off.append(off[-1] + len(p))
        kinds = kinds_for_tokens(pieces, byte_spans(spans, text))

        for depth in depths:
            if depth >= len(pieces):
                print(f"  -- {name}: only {len(pieces)} tokens, skipping depth {depth}",
                      file=sys.stderr)
                continue
            # snap to the first assistant-block start at or after the requested depth, so both
            # arms are asked to begin a turn rather than resume mid-sentence
            P = next((i for i in range(depth, len(pieces))
                      if kinds[i].startswith("assistant/")
                      and not kinds[i - 1].startswith("assistant/")), None)
            if P is None or P >= len(pieces) - 1:
                print(f"  -- {name}: no assistant boundary at/after {depth}", file=sys.stderr)
                continue

            for arm, start_tok in (("deep", 0), ("shallow", max(0, P - args.shallow))):
                prompt = raw[off[start_tok]:off[P]].decode("utf-8", "replace")
                ppath = args.out_dir / f"{name}.d{depth}.{arm}.prompt.txt"
                ppath.write_text(prompt, encoding="utf-8")

                n_ctx = P - start_tok + args.predict + 256
                gen, err = run_generation(args, ppath, n_ctx)
                if gen is None:
                    print(f"  !! {name} d{depth} {arm}: {err}", file=sys.stderr)
                    continue
                (args.out_dir / f"{name}.d{depth}.{arm}.gen.txt").write_text(gen, encoding="utf-8")

                m = metrics(gen, prompt)
                m.update(segment=name, depth=depth, arm=arm, ctx_tokens=P - start_tok)
                rows.append(m)
                print(f"  {name[:24]:24} d{depth:<6} {arm:<8} "
                      f"rep4={m['rep4']:5.1f} distinct2={m['distinct2']:.3f} "
                      f"copy8={m['copy8']:5.1f} loop={m['loop']:4d}", file=sys.stderr)

    write_results(args, rows)


if __name__ == "__main__":
    main()

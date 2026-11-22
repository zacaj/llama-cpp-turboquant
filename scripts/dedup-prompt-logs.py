#!/usr/bin/env python3
"""Dedup files in a flat log directory by content.

Groups regular files by size, then by content, and for each group of
matching files replaces every file but the newest (by mtime) with a relative
symlink to the newest one.

Prompt logs carry a per-request "timestamp" field that makes two otherwise
identical requests hash differently, so JSON files are compared with that
field stripped out. Two files that differ ONLY in "timestamp" are still
treated as duplicates; files that differ in any other field are not.

Usage:
    dedup-prompt-logs.py [DIR] [--apply] [--recursive]

By default DIR is data/logs/prompts relative to the repo root, and the script
only prints what it would do (dry run). Pass --apply to actually replace files.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "logs", "prompts")

IGNORED_KEYS = {"timestamp"}


def iter_files(root, recursive):
    if recursive:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                path = os.path.join(dirpath, name)
                if not os.path.islink(path) and os.path.isfile(path):
                    yield path
    else:
        for name in os.listdir(root):
            path = os.path.join(root, name)
            if not os.path.islink(path) and os.path.isfile(path):
                yield path


def content_hash(path):
    """Hash a file's content, ignoring IGNORED_KEYS for JSON objects.

    Falls back to hashing the raw bytes for anything that isn't a JSON object,
    so this still works as a plain byte-for-byte dedup on non-JSON files.
    """
    with open(path, "rb") as f:
        raw = f.read()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return hashlib.sha256(raw).hexdigest()
    if isinstance(data, dict):
        data = {k: v for k, v in data.items() if k not in IGNORED_KEYS}
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default=DEFAULT_DIR, help="directory to dedup (default: %(default)s)")
    ap.add_argument("--apply", action="store_true", help="actually replace duplicates with symlinks (default: dry run)")
    ap.add_argument("--recursive", action="store_true", help="recurse into subdirectories")
    args = ap.parse_args()

    root = os.path.abspath(args.dir)
    if not os.path.isdir(root):
        print(f"error: not a directory: {root}", file=sys.stderr)
        sys.exit(1)

    by_size = defaultdict(list)
    for path in iter_files(root, args.recursive):
        by_size[os.path.getsize(path)].append(path)

    candidates = {size: paths for size, paths in by_size.items() if len(paths) > 1}
    total_files = sum(len(p) for p in by_size.values())
    print(f"scanned {total_files} files under {root}, {sum(len(p) for p in candidates.values())} share a size with another file")

    replaced = 0
    bytes_saved = 0
    for size, paths in candidates.items():
        by_content = defaultdict(list)
        for path in paths:
            by_content[content_hash(path)].append(path)

        for digest, dupes in by_content.items():
            if len(dupes) < 2:
                continue
            dupes.sort(key=lambda p: os.path.getmtime(p))
            newest = dupes[-1]
            for old in dupes[:-1]:
                rel_target = os.path.relpath(newest, os.path.dirname(old))
                if args.apply:
                    os.remove(old)
                    os.symlink(rel_target, old)
                    print(f"replaced {old} -> {rel_target}")
                else:
                    print(f"[dry run] would replace {old} -> {rel_target}")
                replaced += 1
                bytes_saved += size

    verb = "Replaced" if args.apply else "Would replace"
    print(f"{verb} {replaced} file(s), reclaiming {bytes_saved} bytes")
    if not args.apply and replaced:
        print("Re-run with --apply to perform the replacement.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Flag common publication mistakes without printing matched values. Run from the repo root."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 32 * 1024 * 1024  # Avoid loading whole checkpoints or media into memory.

# Match concrete locations and credentials, not guidance about removing them.
RULES = {
    "credential": (
        r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----|://[^\s/:@]+:[^\s/@]+@|"
        r"\b(?:gh[pousr]_|github_pat_|glpat-|nvapi-|sk-|xox[baprs]-)[\w-]{16,}|\bhf_[a-z0-9]{24,}|"
        r"\b(?:[a-z0-9_]{1,50}_)?(?:api[_-]?key|password|token|secret[_-]?key)['\"]?\s*[:=]\s*['\"]?"
        r"(?!example|placeholder|os\.|getenv|process\.|your[_-])[a-z0-9/+_-]{12,}"
    ),
    "internal location": (
        r"\b(?:gitlab-(?:master|internal)|intranet|internal[-.][\w-]{1,63}|[\w-]{1,63}\.corp)\.[a-z0-9.-]+\b|"
        r"\b[\w-]{1,63}\.internal\b|://(?:10\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b|"
        r"/(?:lustre|gpfs|mnt/cluster)/[\w.-]+|/(?:home|Users)/(?!user/|runner/|ubuntu/)[\w.-]+/|"
        r"\bs3://(?!example\b|your[-_])[a-z0-9][a-z0-9.-]{2,}\b"
    ),
    "non-public source": (
        r"\b[\w.-]{1,160}[-_](?:private|internal|unreleased|pre[-_]?release|early[-_]?access|ea)(?:\b|_)|"
        r"\b(?:internal\s+(?:use\s+)?only|not for (?:public )?release|strictly\s+confidential|nvbug[ :#-]+\d+)\b"
    ),
    "unmerged dependency": (
        r"\brefs/(?:pull|merge-requests)/\d+|(?:git fetch[^\n]*\s|@)pull/\d+|\bgh pr checkout \d+|"
        r"/(?:pull|merge_requests)/\d+\.(?:diff|patch)\b"
    ),
}
PATTERNS = [(name, re.compile(pattern, re.I)) for name, pattern in RULES.items()]
SENSITIVE_FILE = re.compile(
    r"(^|/)(?:\.env(?:\.(?!example$|sample$).*)?|id_(?:rsa|ed25519)|[^/]+\.(?:key|p12|pfx))$", re.I
)


def git(*args):
    return subprocess.run(
        ["git", "-c", "protocol.allow=never", "--literal-pathspecs", *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ).stdout


def staged(paths):
    # Raw records carry the new blob ID, even for partial staging and renames.
    if git("rev-parse", "--show-prefix").strip():
        raise ValueError
    records = iter(git("diff", "--cached", "--raw", "--no-abbrev", "--no-renames", "-z", "--", *paths).split(b"\0"))
    for record in records:
        if not record:
            break
        _, mode, _, oid, status = record.split()
        path = os.fsdecode(next(records))
        if status == b"D":
            continue
        if mode not in (b"100644", b"100755", b"120000"):
            raise ValueError
        size = int(git("cat-file", "-s", oid))
        yield path, git("cat-file", "blob", oid) if size <= MAX_BYTES else None


def sources(path, relative=None):
    # Only scan publishable names. A source may be under a personal home directory.
    relative = relative or Path(path.name)
    if ".git" in path.parts:
        return
    if path.is_symlink():
        yield str(relative), os.fsencode(os.readlink(path))
    elif path.is_dir():
        for child in sorted(path.iterdir()):
            yield from sources(child, relative / child.name)
    elif path.is_file():
        yield str(relative), path.read_bytes() if path.stat().st_size <= MAX_BYTES else None
    else:
        raise ValueError


def matches(text):
    return {name for name, pattern in PATTERNS if pattern.search(text)}


def inspect(path, data):
    if data is None:
        yield "review", "large file (content not scanned)"
        return
    if b"\0" in data:
        yield "review", "binary artifact"
        return
    text = data.decode("utf-8", "replace")
    if text.startswith("version https://git-lfs.github.com/spec/"):
        yield "review", "Git LFS object"
    if re.search(r"(^|/)(?:outputs|artifacts|\.ipynb_checkpoints)/|\.(?:log|zip|gz|tar|bin)$", path, re.I):
        yield "review", "generated artifact or archive"
    notebook = path.lower().endswith(".ipynb")
    if notebook:
        # Decode escaped names, URLs and strings in outputs and metadata too.
        book = json.loads(text)
        if not isinstance(book, dict) or not isinstance(book.get("cells"), list):
            raise ValueError
        text = json.dumps(book, ensure_ascii=False).replace("\\n", "\n")
        if any(cell.get("outputs") or cell.get("attachments") for cell in book["cells"]):
            yield "review", "notebook outputs or attachments"
    for rule, pattern in PATTERNS:
        if match := pattern.search(text):
            line = "" if notebook else f" at line {1 + text.count(chr(10), 0, match.start())}"
            yield "block", rule + line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="scan Git index changes, optionally limited to paths")
    parser.add_argument("paths", nargs="*", type=Path, help="source files or directories to review before migration")
    args, unknown = parser.parse_known_args()
    if unknown:
        parser.error("unexpected argument")
    if not args.staged and not args.paths:
        parser.error("specify --staged or source paths")
    count = blocked = reviews = 0
    files = staged(args.paths) if args.staged else (item for path in args.paths for item in sources(path))
    try:
        for count, (path, data) in enumerate(files, 1):
            issues = matches(path)
            if SENSITIVE_FILE.search(path):
                issues.add("credential file")
            # Filenames and tool errors can themselves contain the offending value.
            label = f"file #{count}" if issues or not path.isprintable() else path
            for rule in sorted(issues):
                print(f"{label}: block: {rule} in filename")
                blocked += 1
            for severity, reason in inspect(path, data):
                print(f"{label}: {severity}: {reason}")
                blocked += severity == "block"
                reviews += severity == "review"
    except (OSError, ValueError, AttributeError, RecursionError, subprocess.CalledProcessError):
        print(
            "Scan incomplete. Check repository root, selected paths, index entries and notebook JSON.", file=sys.stderr
        )
        return 2
    print(f"Scanned {count} file(s), {blocked} blocking finding(s), {reviews} manual review(s).")
    return int(bool(blocked))


if __name__ == "__main__":
    sys.exit(main())

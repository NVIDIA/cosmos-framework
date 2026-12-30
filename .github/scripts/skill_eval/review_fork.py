# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Metadata-only review after the hosted gate authorizes a maintainer's comment.

Read JSON from the base repository's REST API. Never follow a fork-provided
URL, execute a file, or send candidate text to logs or the step summary.
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
from pathlib import Path

SKILL_GROUPS = ("inference", "optimizations")
SHA = re.compile(r"[0-9a-f]{40}")
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
MAX_CONFIG = 256 * 1024
MAX_CONFIGS = 32


def get(repo, endpoint, *, blob=False):
    # A fixed host and no redirects keep the job token confined to GitHub.
    conn = http.client.HTTPSConnection("api.github.com", timeout=10)
    limit = MAX_CONFIG if blob else 4 * 1024**2
    try:
        headers = {
            "Accept": "application/vnd.github.raw+json" if blob else "application/vnd.github+json",
            "Authorization": "Bearer " + os.environ["GH_TOKEN"],
            "User-Agent": "cosmos-skill-eval-review",
        }
        conn.request("GET", f"/repos/{repo}/{endpoint}", headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError
        return data if blob else json.loads(data)
    finally:
        conn.close()


def snapshot(repo, number, sha):
    pr = get(repo, f"pulls/{number}")
    base, head = pr["base"], pr["head"]
    if not (
        pr["number"] == number
        and pr["state"] == "open"
        and base["repo"]["full_name"] == repo
        and head["repo"]["fork"] is True
        and head["repo"]["id"] != base["repo"]["id"]
        and head["sha"] == sha
        and 0 <= pr["changed_files"] <= 3000
    ):
        raise ValueError
    return base["sha"], head["repo"]["id"], pr["changed_files"]


def inspect_config(repo, sha):
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError
        return obj

    def invalid_constant(_):
        raise ValueError

    if not SHA.fullmatch(sha):
        raise ValueError
    raw = get(repo, f"git/blobs/{sha}", blob=True)
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest() != sha:
        raise ValueError
    config = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    cases = config["evals"]
    if not isinstance(cases, list) or not cases:
        raise ValueError
    seen = set()
    gpu_counts = []
    for case in cases:
        name = case["id"]
        if not IDENTIFIER.fullmatch(name) or name in seen:
            raise ValueError
        seen.add(name)
        if any(not isinstance(case[key], str) or not case[key].strip() for key in ("prompt", "expected_outcome")):
            raise ValueError
        count = case.get("gpus")
        if count is None:
            count = config.get("gpus", 0)
        if type(count) is not int or not 0 <= count <= 1024:
            raise ValueError
        gpu_counts.append(count)
    return gpu_counts


def review(repo, number, sha, skills_dir):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or number < 1 or not SHA.fullmatch(sha):
        raise ValueError
    initial = snapshot(repo, number, sha)
    changed = initial[2]
    groups = "|".join(map(re.escape, SKILL_GROUPS))
    prefix = f"(?:(?:{groups})/)?" if skills_dir == ".agents/skills" else ""
    pattern = re.compile(re.escape(skills_dir) + "/" + prefix + r"[^/]+/eval/eval\.config")
    reserved = (
        re.compile(re.escape(skills_dir) + f"/(?:{groups})/(?:(?:{groups})/)?(?:SKILL\\.md|eval(?:/.*|$))")
        if skills_dir == ".agents/skills"
        else None
    )
    paths = set()
    configs = removed = 0
    counts = []
    for offset in range(0, changed, 100):
        files = get(repo, f"pulls/{number}/files?per_page=100&page={offset // 100 + 1}")
        if len(files) != min(100, changed - offset):
            raise ValueError
        for file in files:
            path = file["filename"]
            if path in paths:
                raise ValueError
            paths.add(path)
            if file["status"] == "renamed" and pattern.fullmatch(file["previous_filename"]):
                removed += 1
            if reserved and file["status"] != "removed" and reserved.fullmatch(path):
                raise ValueError
            if not pattern.fullmatch(path):
                continue
            if file["status"] == "removed":
                removed += 1
                continue
            configs += 1
            if configs > MAX_CONFIGS:
                raise ValueError
            counts.extend(inspect_config(repo, file["sha"]))
    if snapshot(repo, number, sha) != initial:
        raise ValueError
    return (
        "## Fork review · static checks only\n\n"
        f"PR #{number} at `{sha}`\n\n"
        "| Changed files | Configs checked | Config paths removed or renamed | Cases | GPU cases | Max GPUs per case |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"| {changed} | {configs} | {removed} | {len(counts)} | {sum(n > 0 for n in counts)} | {max(counts, default=0)} |\n\n"
        "No fork code ran. No GPU evaluations were scheduled. Case counts cover only changed configs.\n\n"
        "A maintainer must review the complete diff at this exact head, including scripts and dependencies. "
        "Transplant only approved changes onto a branch in this repository, verify the resulting diff, "
        "then open a same-repository PR and request `/run-skill-eval` there. Review again if the fork head changes.\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-dir", choices=[".agents/skills", "skills"], default=".agents/skills")
    args = parser.parse_args(argv)
    try:
        summary = review(
            os.environ["GITHUB_REPOSITORY"], int(os.environ["PR_NUMBER"]), os.environ["HEAD_SHA"], args.skills_dir
        )
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError, AttributeError, RecursionError):
        # Exceptions can contain response bytes, filenames or other untrusted data.
        sys.exit("Fork review failed. Verify the open fork head, file list and evaluation configs. No GPU job started.")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as target:
        target.write(summary)


if __name__ == "__main__":
    main()

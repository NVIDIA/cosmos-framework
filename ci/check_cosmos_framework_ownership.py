#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Enforce explicit ownership for every tracked file under ``cosmos_framework/``.

Every tracked file under ``cosmos_framework/`` must belong to at least one of:
1. Sync-managed destinations in ``.file_mapping.json`` (or ``.posttrain_file_mapping.json`` while present).
2. Explicit OSS-maintained entries in ``ci/oss_owned_paths.json`` (``owned_subtrees`` or ``owned_files``).

In addition, dead entries in ``ci/oss_owned_paths.json`` (subtrees matching no unmapped files on disk,
or ``owned_files`` entries missing from disk) are reported so stale orphan allowlists cannot accumulate.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = REPO_ROOT / "ci" / "oss_owned_paths.json"


@dataclass(frozen=True)
class OwnershipFinding:
    kind: str
    path: str
    detail: str


def _tracked_cosmos_framework_files(repo_root: Path) -> set[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "ls-files", "--", "cosmos_framework"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        tracked = {ln.strip() for ln in out.splitlines() if ln.strip() and (repo_root / ln.strip()).is_file()}
        if tracked:
            return tracked
    except (OSError, subprocess.CalledProcessError):
        pass
    fw_root = repo_root / "cosmos_framework"
    if not fw_root.is_dir():
        return set()
    return {
        p.relative_to(repo_root).as_posix()
        for p in fw_root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc")
    }


def _mapped_destinations(repo_root: Path) -> set[str]:
    mapped: set[str] = set()
    for name in (".file_mapping.json", ".posttrain_file_mapping.json"):
        manifest_path = repo_root / name
        if not manifest_path.is_file():
            continue
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in doc.get("files", {}).values():
            dest = row if isinstance(row, str) else row.get("destination", "")
            if dest.startswith("cosmos_framework/"):
                mapped.add(dest)
    return mapped


def check_ownership(repo_root: Path = REPO_ROOT, policy_path: Path | None = None) -> list[OwnershipFinding]:
    resolved_policy = policy_path or (repo_root / "ci" / "oss_owned_paths.json")
    if not resolved_policy.is_file():
        return [OwnershipFinding("missing-policy", resolved_policy.as_posix(), "ownership manifest not found")]

    policy = json.loads(resolved_policy.read_text(encoding="utf-8"))
    subtrees: list[str] = [str(item["prefix"]).rstrip("/") for item in policy.get("owned_subtrees", [])]
    owned_files: set[str] = {str(p) for p in policy.get("owned_files", [])}

    tracked = _tracked_cosmos_framework_files(repo_root)
    mapped = _mapped_destinations(repo_root)
    unmapped = tracked - mapped

    findings: list[OwnershipFinding] = []

    # 1. Every owned_subtree must cover >=1 unmapped file and must not overlap sync-mapped destinations.
    subtree_covered: set[str] = set()
    for prefix in sorted(subtrees):
        matched_unmapped = {f for f in unmapped if f == prefix or f.startswith(prefix + "/")}
        matched_mapped = {f for f in mapped if f == prefix or f.startswith(prefix + "/")}
        if matched_mapped:
            findings.append(
                OwnershipFinding(
                    "mixed-owned-subtree",
                    prefix,
                    f"subtree overlaps {len(matched_mapped)} sync-mapped destination(s); list individual files in owned_files instead",
                )
            )
        if not matched_unmapped:
            findings.append(
                OwnershipFinding("stale-owned-subtree", prefix, "subtree matches zero unmapped files on disk")
            )
        subtree_covered.update(matched_unmapped)

    # 2. Every owned_files entry must exist on disk and must not duplicate an owned_subtree.
    for path in sorted(owned_files):
        if path not in tracked:
            findings.append(OwnershipFinding("stale-owned-file", path, "declared owned_files path does not exist"))
        elif path in subtree_covered:
            findings.append(
                OwnershipFinding("redundant-owned-file", path, "already covered by an owned_subtrees prefix")
            )

    # 3. Strict partition: zero unowned implicit orphans under cosmos_framework/.
    accounted = mapped | subtree_covered | owned_files
    for orphan in sorted(tracked - accounted):
        findings.append(
            OwnershipFinding(
                "unowned-orphan",
                orphan,
                "neither mapped in .file_mapping.json/.posttrain_file_mapping.json nor declared in ci/oss_owned_paths.json",
            )
        )

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--policy", type=Path, default=None)
    args = parser.parse_args(argv)

    findings = check_ownership(args.repo_root.resolve(), args.policy.resolve() if args.policy else None)
    for item in findings:
        print(f"OWNERSHIP {item.path} [{item.kind}] -> {item.detail}")
    print(f"cosmos-framework-ownership: {len(findings)} finding(s).")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())

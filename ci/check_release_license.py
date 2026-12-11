# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reject conflicting release notices without relicensing upstream material.

Files without a separate license inherit the root LICENSE. Explicit NVIDIA-only
headers must agree with it. Restrictive notices are scanned in all tracked UTF-8
text, including legacy cookbooks, notebook cells/outputs and dot directories.
Exceptions bind a single finding to its exact text and require source evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
POLICY = Path(__file__).with_name("release_license_exceptions.json")
LICENSE = "OpenMDW-1.1"
_SPDX = re.compile(r"^\s*(?:#|//|/\*|\*|<!--)?\s*SPDX-License-Identifier:\s*(.+?)\s*(?:-->|\*/)?$")
_COPYRIGHT = re.compile(r"copyright\s+(?:\(c\)\s*)?\d", re.I)
_RULES = {
    "restricted-notice": re.compile(
        r"\bnvidia\s+(?:(?:corporation|corp\.?|and|affiliates)\s+)*"
        r"(?:proprietary|confidential)\b|"
        r"\b(?:proprietary\s+(?:and\s+)?confidential|confidential\s+(?:and\s+)?proprietary)\b|"
        r"\b(?:internal|private)\s+(?:use|distribution)\s+only\b|"
        r"\b(?:not\s+for|prohibited\s+from)\s+(?:public\s+)?(?:distribution|redistribution)\b|"
        r"^[ \t]*(?:do\s+not|must\s+not)\s+(?:distribute|redistribute|publish)[ \t]*[.!]?[ \t]*$|"
        r"\b(?:this\s+(?:file|document|software|code|recipe)|license)\s*(?:is|:)\s*"
        r"(?:private|proprietary|confidential)\b|"
        r"^[ \t]*(?:confidential|proprietary|private|private\s+and\s+confidential)[ \t]*[.!]?[ \t]*$",
        re.I | re.M,
    ),
    "restricted-use": re.compile(
        r"\bnon[ -]?commercial(?:ly)?\b|\bresearch[ -]+(?:use[ -]+)?only\b|"
        r"\b(?:research|evaluation)\s+(?:use|purposes)\s+only\b|"
        r"\bcommercial\s+use\s+(?:is\s+)?(?:not\s+(?:permitted|allowed)|prohibited)\b",
        re.I,
    ),
}


@dataclass(frozen=True)
class Finding:
    path: str
    location: str
    rule: str
    sha256: str


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({c: "-" for c in "‐‑‒–—−"}))
    text = re.sub(r"(?m)^[ \t]*(?://|/\*|\*|#|<!--)[ \t]?", "", text)
    return re.sub(r"[*_`<>]", "", text)


def scan_text(path: str, text: str, location: str = "") -> list[Finding]:
    findings: list[Finding] = []
    lines = text.splitlines()
    normalized = normalize(text)
    # Normalization preserves line breaks; scan once across wrapped notices.
    for rule, pattern in _RULES.items():
        for match in pattern.finditer(normalized):
            start = normalized.count("\n", 0, match.start())
            end = normalized.count("\n", 0, match.end())
            excerpt = "\n".join(lines[start : end + 1])
            finding = Finding(path, f"{location}{start + 1}", rule, digest(excerpt))
            if finding not in findings:
                findings.append(finding)

    header = lines[:40]
    copyrights = [line for line in header if _COPYRIGHT.search(line)]
    third_party = any("nvidia" not in line.lower() for line in copyrights)
    if not third_party:
        for index, line in enumerate(header):
            match = _SPDX.search(line)
            if match and match[1].strip() != LICENSE:
                findings.append(Finding(path, f"{location}{index + 1}", "nvidia-license-override", digest(line)))
    if path.endswith(".md") and lines and lines[0] == "---":
        for index, line in enumerate(lines[1:], 1):
            if line == "---":
                break
            match = re.fullmatch(r"license:\s*['\"]?([^'\"]+)['\"]?\s*", line)
            if match and match[1].strip() != LICENSE:
                findings.append(Finding(path, f"{location}{index + 1}", "nvidia-license-override", digest(line)))
    return findings


def scan_file(path: str, text: str) -> list[Finding]:
    if path.endswith(".ipynb"):
        try:
            notebook = json.loads(text)
            cells = notebook["cells"]
            if not isinstance(cells, list):
                raise ValueError("cells must be a list")
            findings = []
            for index, cell in enumerate(cells):
                source = cell["source"]
                source = "".join(source) if isinstance(source, list) else source
                findings.extend(scan_text(path, source, f"cell-{index + 1}:"))
                for output_index, output in enumerate(cell.get("outputs", [])):
                    for key, value in output.items():
                        if key in {"text", "traceback"}:
                            value = "".join(value) if isinstance(value, list) else value
                            findings.extend(scan_text(path, value, f"cell-{index + 1}:output-{output_index + 1}:"))
                        elif key == "data":
                            for mime, value in value.items():
                                if mime.startswith("text/"):
                                    value = "".join(value) if isinstance(value, list) else value
                                    findings.extend(
                                        scan_text(path, value, f"cell-{index + 1}:output-{output_index + 1}:")
                                    )
            return findings
        except (ValueError, KeyError, TypeError, AttributeError):
            return [Finding(path, "1", "unreadable-notebook", digest(text))]
    findings = scan_text(path, text)
    if Path(path).name == "pyproject.toml":
        try:
            metadata = tomllib.loads(text).get("project", {})
            license_value = metadata.get("license", "")
            if isinstance(license_value, dict):
                license_value = license_value.get("text", "")
            if license_value and license_value not in {LICENSE, f"LicenseRef-{LICENSE}", f"{LICENSE} AND Apache-2.0"}:
                findings.append(Finding(path, "1", "package-license-override", digest(license_value)))
        except (ValueError, TypeError):
            findings.append(Finding(path, "1", "unreadable-package-metadata", digest(text)))
    return findings


def load_exceptions(path: Path) -> dict[tuple[str, str, str], dict]:
    entries = json.loads(path.read_text(encoding="utf-8"))["exceptions"]
    result = {}
    for item in entries:
        key = (item["path"], item["rule"], item["sha256"])
        if (
            key in result
            or not item.get("reason", "").strip()
            or not item.get("source", "").strip()
            or item["rule"] not in {*_RULES, "nvidia-license-override", "package-license-override"}
            or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
            or type(item.get("count", 1)) is not int
            or item.get("count", 1) < 1
            or Path(item["path"]).is_absolute()
            or ".." in Path(item["path"]).parts
            or any(c in item["path"] for c in "*?[]")
        ):
            raise ValueError("Invalid or duplicate release-license exception")
        result[key] = item
    return result


def apply_exceptions(findings: list[Finding], exceptions: dict) -> tuple[list[Finding], list[tuple]]:
    counts: Counter = Counter()
    unexpected = []
    for finding in findings:
        key = (finding.path, finding.rule, finding.sha256)
        counts[key] += 1
        if key not in exceptions or counts[key] > exceptions[key].get("count", 1):
            unexpected.append(finding)
    stale = [key for key, item in exceptions.items() if counts[key] < item.get("count", 1)]
    return unexpected, stale


def scan_repo(root: Path) -> list[Finding]:
    # Git is mandatory: failure to enumerate the release must fail CI.
    raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    findings = []
    for relative in raw.decode().split("\0"):
        if not relative:
            continue
        path = root / relative
        if path.is_symlink():
            # Contents of in-tree symlink targets are checked by their tracked path.
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(scan_file(relative, text))
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    if "OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)" not in license_text:
        findings.append(Finding("LICENSE", "1", "root-license", digest(license_text)))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--exceptions", type=Path, default=POLICY)
    args = parser.parse_args()
    exceptions = load_exceptions(args.exceptions)
    findings = scan_repo(args.root)
    unexpected, stale = apply_exceptions(findings, exceptions)
    for finding in unexpected:
        # Never echo a potentially confidential statement in public Actions logs.
        print(f"LICENSE {finding.path}:{finding.location} [{finding.rule}] sha256={finding.sha256}")
    for path, rule, sha in stale:
        print(f"STALE EXCEPTION {path} [{rule}] sha256={sha}; remove or re-review the exception")
    print(f"release-license: {len(unexpected)} conflict(s), {len(findings) - len(unexpected)} documented exception(s)")
    return int(bool(unexpected or stale))


if __name__ == "__main__":
    raise SystemExit(main())

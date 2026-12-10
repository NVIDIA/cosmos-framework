# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Audit SPDX headers, license metadata consistency, NOTICE attributions, and binary weights."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")

_SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*(\S+)")
_COPYRIGHT_RE = re.compile(r"Copyright\s+(?:\(c\)\s*)?[^\n]{0,120}", re.IGNORECASE)
_BINARY_WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin", ".h5"}
_ALLOWLISTED_BINARY_PREFIXES = ("tests/data/",)


@dataclass(frozen=True)
class LicenseFinding:
    path: str
    rule: str
    detail: str


def _tracked_files(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True, stderr=subprocess.DEVNULL)
        return [root / rel for rel in out.splitlines() if rel]
    except (OSError, subprocess.CalledProcessError):
        return sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)


def scan_repo(root: Path) -> list[LicenseFinding]:
    findings: list[LicenseFinding] = []
    notice_path = root / "NOTICE"
    notice_text = notice_path.read_text(encoding="utf-8", errors="ignore") if notice_path.is_file() else ""

    tracked = _tracked_files(root)

    # 1. Check SPDX presence, OpenMDW compliance, and third-party copyright attributions in cosmos_framework/**/*.py
    for path in tracked:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()

        # Binary model weight admission check across entire repo
        if path.suffix.lower() in _BINARY_WEIGHT_SUFFIXES:
            if not rel.startswith(_ALLOWLISTED_BINARY_PREFIXES):
                findings.append(
                    LicenseFinding(
                        path=rel,
                        rule="unapproved-binary-weight",
                        detail="Binary model weight tracked in Git requires IP/license approval and NOTICE entry.",
                    )
                )
            continue

        if not rel.startswith("cosmos_framework/") or not rel.endswith(".py"):
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")
        header = "\n".join(text.splitlines()[:40])
        spdx_matches = _SPDX_RE.findall(header)

        non_nvidia_copyrights = [
            m.group(0).strip()
            for m in _COPYRIGHT_RE.finditer(header)
            if "NVIDIA" not in m.group(0).upper()
        ]

        if not spdx_matches:
            findings.append(
                LicenseFinding(
                    path=rel,
                    rule="missing-spdx-header",
                    detail="Python file under cosmos_framework/ is missing SPDX-License-Identifier.",
                )
            )
        elif non_nvidia_copyrights:
            # Upstream third-party file must not be silently relabeled purely as OpenMDW-1.1
            if spdx_matches == ["OpenMDW-1.1"]:
                findings.append(
                    LicenseFinding(
                        path=rel,
                        rule="third-party-license-override",
                        detail="File carries non-NVIDIA copyright but declares only SPDX-License-Identifier: OpenMDW-1.1.",
                    )
                )
        else:
            if any(spdx != "OpenMDW-1.1" for spdx in spdx_matches):
                findings.append(
                    LicenseFinding(
                        path=rel,
                        rule="non-openmdw-spdx",
                        detail=f"Unexpected SPDX identifier(s): {', '.join(spdx_matches)}",
                    )
                )

        if non_nvidia_copyrights and rel not in notice_text:
            findings.append(
                LicenseFinding(
                    path=rel,
                    rule="missing-notice-attribution",
                    detail="File carries non-NVIDIA copyright header but is not referenced in NOTICE.",
                )
            )

    # 2. Check pyproject.toml license metadata consistency & duplicate package manifests
    nested_pyproject = root / "cosmos_framework" / "pyproject.toml"
    if nested_pyproject.is_file():
        findings.append(
            LicenseFinding(
                path="cosmos_framework/pyproject.toml",
                rule="duplicate-package-manifest",
                detail="Nested cosmos_framework/pyproject.toml duplicates root pyproject.toml.",
            )
        )
        try:
            meta = tomllib.loads(nested_pyproject.read_text(encoding="utf-8")).get("project", {})
            lic = meta.get("license")
            lic_text = lic.get("text", "") if isinstance(lic, dict) else str(lic or "")
            if "OpenMDW-1.1" not in lic_text:
                findings.append(
                    LicenseFinding(
                        path="cosmos_framework/pyproject.toml",
                        rule="license-metadata-conflict",
                        detail=f"Nested package license {lic_text!r} conflicts with OpenMDW-1.1.",
                    )
                )
        except Exception as exc:
            findings.append(
                LicenseFinding(
                    path="cosmos_framework/pyproject.toml",
                    rule="invalid-pyproject",
                    detail=str(exc),
                )
            )

    return sorted(findings, key=lambda f: (f.path, f.rule, f.detail))


def _finding_key(f: LicenseFinding) -> list[str]:
    return [f.path, f.rule]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline and fail on all findings.")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON.")
    args = parser.parse_args()

    findings = scan_repo(args.root)

    if args.update_baseline:
        data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else {}
        data["spdx_and_licenses"] = [list(x) for x in sorted({tuple(_finding_key(f)) for f in findings})]
        args.baseline.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated spdx_and_licenses baseline with {len(data['spdx_and_licenses'])} entries in {args.baseline}.")
        return 0

    baseline_keys: set[tuple[str, str]] = set()
    if not args.no_baseline and args.baseline.is_file():
        raw = json.loads(args.baseline.read_text(encoding="utf-8")).get("spdx_and_licenses", [])
        baseline_keys = {(item[0], item[1]) for item in raw}

    new_findings = [f for f in findings if tuple(_finding_key(f)) not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"spdx-and-licenses: {len(new_findings)} new finding(s), {baselined_count} tracked in baseline "
        f"(total {len(findings)})."
    )
    for f in new_findings:
        print(f"LICENSE {f.path} [{f.rule}]: {f.detail}")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Audit SPDX headers, proprietary header leaks, license metadata consistency, NOTICE attributions, and binary weights."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")

_SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([^\n#]+)")
_COPYRIGHT_RE = re.compile(r"Copyright\s+(?:\(c\)\s*)?[^\n]{0,120}", re.IGNORECASE)
_PROPRIETARY_HEADER_RE = re.compile(
    r"(?i)(?:"
    r"nvidia\s+proprietary(?:\s+(?:technology|and\s+confidential))?"
    r"|strictly\s+confidential"
    r"|proprietary\s+and\s+confidential"
    r"|LicenseRef-NvidiaProprietary"
    r"|All\s+rights\s+reserved\.\s*Do\s+not\s+distribute"
    r")"
)
_BINARY_WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin", ".h5"}
_ALLOWLISTED_BINARY_PREFIXES = ("tests/data/",)
_PROPRIETARY_SCAN_SKIP_PATHS = frozenset(
    {
        "ATTRIBUTIONS.md",
        "THIRD_PARTY_LICENSES",
        "OSS_RELEASE_CRITERIA.md",
        "ci/check_spdx_and_licenses.py",
        "ci/oss_compliance_test.py",
        "ci/oss_compliance_baseline.json",
    }
)
_PROPRIETARY_SCAN_SKIP_PREFIXES = (".agents/skills/cookbooks/cosmos3/nim/acknowledgements/",)
_NON_BASELINABLE_RULES = frozenset({"proprietary-confidential-header"})
_MAX_HEADER_SCAN_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class LicenseFinding:
    path: str
    rule: str
    detail: str


def _extract_spdx_identifiers(header: str) -> list[str]:
    identifiers: list[str] = []
    for match in _SPDX_RE.finditer(header):
        value = re.sub(r"\s*-->\s*$", "", match.group(1)).strip()
        if value:
            identifiers.append(value)
    return identifiers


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

    for path in tracked:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()

        # 1. Binary model weight admission check across entire repo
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

        # 2. Hard-block proprietary/confidential headers across all tracked text files
        if (
            rel not in _PROPRIETARY_SCAN_SKIP_PATHS
            and not rel.startswith(_PROPRIETARY_SCAN_SKIP_PREFIXES)
            and path.stat().st_size <= _MAX_HEADER_SCAN_BYTES
        ):
            raw = path.read_bytes()
            if b"\x00" not in raw[:8192]:
                text_for_header = raw.decode("utf-8", errors="ignore")
                first_lines = "\n".join(text_for_header.splitlines()[:50])
                prop_match = _PROPRIETARY_HEADER_RE.search(first_lines)
                if prop_match:
                    findings.append(
                        LicenseFinding(
                            path=rel,
                            rule="proprietary-confidential-header",
                            detail=(
                                f"File header contains proprietary/confidential notice ({prop_match.group(0)!r}); "
                                "replace with the public SPDX license header."
                            ),
                        )
                    )

        # 3. Check installable pyproject.toml files for explicit [project].license metadata
        if path.name == "pyproject.toml" and rel != "cosmos_framework/pyproject.toml":
            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                findings.append(
                    LicenseFinding(
                        path=rel,
                        rule="invalid-pyproject",
                        detail=str(exc),
                    )
                )
            else:
                project = data.get("project")
                uv_pkg = data.get("tool", {}).get("uv", {}).get("package", True)
                if isinstance(project, dict) and uv_pkg is not False:
                    lic = project.get("license")
                    lic_text = lic.get("text", "") if isinstance(lic, dict) else str(lic or "")
                    if not lic_text.strip():
                        findings.append(
                            LicenseFinding(
                                path=rel,
                                rule="missing-package-license",
                                detail="Installable package pyproject.toml is missing [project].license metadata.",
                            )
                        )

        # 4. Check SPDX presence, OpenMDW compliance, and third-party copyright attributions in cosmos_framework/**/*.py
        if not rel.startswith("cosmos_framework/") or not rel.endswith(".py"):
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")
        header = "\n".join(text.splitlines()[:40])
        spdx_matches = _extract_spdx_identifiers(header)

        non_nvidia_copyrights = [
            m.group(0).strip() for m in _COPYRIGHT_RE.finditer(header) if "NVIDIA" not in m.group(0).upper()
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

    # 5. Check nested duplicate package manifest & license metadata conflict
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
        non_baselinable = [f for f in findings if f.rule in _NON_BASELINABLE_RULES]
        if non_baselinable:
            for f in non_baselinable:
                print(f"LICENSE {f.path} [{f.rule}] (non-baselinable): {f.detail}")
            return 1
        data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else {}
        data["spdx_and_licenses"] = [list(x) for x in sorted({tuple(_finding_key(f)) for f in findings})]
        args.baseline.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated spdx_and_licenses baseline with {len(data['spdx_and_licenses'])} entries in {args.baseline}.")
        return 0

    baseline_keys: set[tuple[str, str]] = set()
    if not args.no_baseline and args.baseline.is_file():
        raw = json.loads(args.baseline.read_text(encoding="utf-8")).get("spdx_and_licenses", [])
        baseline_keys = {(item[0], item[1]) for item in raw if item[1] not in _NON_BASELINABLE_RULES}

    new_findings = [
        f for f in findings if f.rule in _NON_BASELINABLE_RULES or tuple(_finding_key(f)) not in baseline_keys
    ]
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

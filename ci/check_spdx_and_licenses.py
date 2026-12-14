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

_SPDX_RE = re.compile(r"(?m)^\s*(?:#|//|<!--)\s*SPDX-License-Identifier:\s*([^\n#]+)")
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
_SPDX_SCAN_PREFIXES = (
    "cosmos_framework/",
    "packages/",
    "nim/",
    "tools/",
    "examples/",
    "tests/",
    "ci/",
    ".agents/skills/",
)
_SPDX_SKIP_PREFIXES = (
    ".agents/skills/evaluation/cosmos3/reasoner/vlmevalkit/",
    ".agents/skills/cookbooks/cosmos3/nim/acknowledgements/",
)
_ALLOWED_OUTER_SPDX = frozenset({"OpenMDW-1.1", "Apache-2.0"})
_NON_BASELINABLE_RULES = frozenset({"proprietary-confidential-header"})
_MAX_HEADER_SCAN_BYTES = 2 * 1024 * 1024
_NOTICE_FILENAMES = ("NOTICE", "THIRD_PARTY_NOTICES.md")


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


def _matches_notice_directory_block(text: str, dir_prefix: str, filename: str) -> bool:
    """Return True if ``filename`` appears in the notice block immediately scoped to ``dir_prefix``."""
    lines = text.splitlines()
    name_re = re.compile(rf"(?<![\w.-]){re.escape(filename)}(?![\w.-])")
    for idx, line in enumerate(lines):
        if dir_prefix not in line:
            continue
        seen_bullet = False
        for follow in lines[idx : idx + 40]:
            stripped = follow.strip()
            if follow is not line and stripped.startswith("#"):
                break
            is_bullet = stripped.startswith(("- ", "* "))
            if is_bullet:
                seen_bullet = True
            elif seen_bullet and not stripped:
                break
            if name_re.search(follow):
                return True
    return False


def _is_attributed_in_notices(rel: str, root: Path, notice_cache: dict[Path, str]) -> bool:
    """Return True if ``rel`` is referenced in root NOTICE or an enclosing package NOTICE/THIRD_PARTY_NOTICES.md."""
    file_path = root / rel
    # Walk from enclosing directories up to repository root
    for ancestor in (file_path.parent, *file_path.parent.parents):
        try:
            rel_from_ancestor = file_path.relative_to(ancestor).as_posix()
        except ValueError:
            break

        for notice_name in _NOTICE_FILENAMES:
            notice_file = ancestor / notice_name
            if notice_file not in notice_cache:
                notice_cache[notice_file] = (
                    notice_file.read_text(encoding="utf-8", errors="ignore") if notice_file.is_file() else ""
                )
            text = notice_cache[notice_file]
            if not text:
                continue
            if rel in text or rel_from_ancestor in text:
                return True
            # Also match structured directory + filename bullet lists (e.g., `dir/` intro followed by `- file.py`)
            parent_rel = Path(rel_from_ancestor).parent.as_posix()
            if parent_rel != "." and _matches_notice_directory_block(text, f"{parent_rel}/", file_path.name):
                return True

        if ancestor == root:
            break
    return False


def scan_repo(root: Path) -> list[LicenseFinding]:
    findings: list[LicenseFinding] = []
    notice_cache: dict[Path, str] = {}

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

        # 4. Check SPDX presence, license consistency, and third-party copyright attributions across all first-party .py files
        if not rel.endswith(".py") or not rel.startswith(_SPDX_SCAN_PREFIXES) or rel.startswith(_SPDX_SKIP_PREFIXES):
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
                    detail="Python file is missing SPDX-License-Identifier.",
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
            if rel.startswith("cosmos_framework/"):
                if any(spdx != "OpenMDW-1.1" for spdx in spdx_matches):
                    findings.append(
                        LicenseFinding(
                            path=rel,
                            rule="non-openmdw-spdx",
                            detail=f"Unexpected SPDX identifier(s): {', '.join(spdx_matches)}",
                        )
                    )
            else:
                if any(spdx not in _ALLOWED_OUTER_SPDX for spdx in spdx_matches):
                    findings.append(
                        LicenseFinding(
                            path=rel,
                            rule="unexpected-spdx",
                            detail=f"Unexpected SPDX identifier(s) for NVIDIA-authored file: {', '.join(spdx_matches)}",
                        )
                    )

        if non_nvidia_copyrights and not _is_attributed_in_notices(rel, root, notice_cache):
            findings.append(
                LicenseFinding(
                    path=rel,
                    rule="missing-notice-attribution",
                    detail="File carries non-NVIDIA copyright header but is not referenced in NOTICE or THIRD_PARTY_NOTICES.md.",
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

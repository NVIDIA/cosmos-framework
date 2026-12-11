# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Ratchet-baselined wrapper around ``uv audit --frozen --output-format json``.

Prevents newly introduced dependency CVEs or adverse project statuses while
tracking pre-existing lockfile findings in ``ci/oss_compliance_baseline.json``
until coordinated dependency upgrades clear them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")


@dataclass(frozen=True)
class AuditFinding:
    kind: str  # "vuln" or "adverse"
    package: str
    version: str
    identifier: str  # advisory id or adverse status
    summary: str = ""


def parse_uv_audit_json(payload: str) -> list[AuditFinding]:
    """Parse and validate ``uv audit --output-format json`` stdout into sorted AuditFindings."""
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("Invalid uv audit JSON report: root must be an object.")
    if "vulnerabilities" not in data or "adverse_statuses" not in data:
        raise ValueError("Incomplete uv audit JSON report: missing 'vulnerabilities' or 'adverse_statuses'.")
    raw_vulns = data["vulnerabilities"]
    raw_adverse = data["adverse_statuses"]
    if not isinstance(raw_vulns, list) or not isinstance(raw_adverse, list):
        raise ValueError("Invalid uv audit JSON report: 'vulnerabilities' and 'adverse_statuses' must be lists.")

    findings: list[AuditFinding] = []
    for vuln in raw_vulns:
        if not isinstance(vuln, dict):
            raise ValueError("Invalid uv audit JSON report: vulnerability entry must be an object.")
        dep = vuln.get("dependency")
        if not isinstance(dep, dict) or not dep.get("name"):
            raise ValueError("Invalid uv audit JSON report: vulnerability missing dependency.name.")
        identifier = str(vuln.get("id") or vuln.get("display_id") or "")
        if not identifier:
            raise ValueError("Invalid uv audit JSON report: vulnerability missing advisory id.")
        findings.append(
            AuditFinding(
                kind="vuln",
                package=str(dep["name"]),
                version=str(dep.get("version", "")),
                identifier=identifier,
                summary=str(vuln.get("summary") or ""),
            )
        )
    for adv in raw_adverse:
        if not isinstance(adv, dict) or not adv.get("name") or not adv.get("status"):
            raise ValueError("Invalid uv audit JSON report: adverse status entry missing name or status.")
        findings.append(
            AuditFinding(
                kind="adverse",
                package=str(adv["name"]),
                version="",
                identifier=str(adv["status"]),
                summary=str(adv.get("reason") or ""),
            )
        )
    return sorted(set(findings), key=lambda f: (f.kind, f.package, f.version, f.identifier))


def run_uv_audit(root: Path, uv_bin: str = "uv") -> list[AuditFinding]:
    proc = subprocess.run(
        [uv_bin, "audit", "--frozen", "--output-format", "json"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    # uv audit exits 0 (clean) or 1 (findings present); any other exit code indicates execution failure.
    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"uv audit failed with unexpected exit code {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not proc.stdout.strip():
        raise RuntimeError(f"uv audit produced no JSON output (exit={proc.returncode}): {proc.stderr.strip()}")
    findings = parse_uv_audit_json(proc.stdout)
    if proc.returncode == 1 and not findings:
        raise RuntimeError(
            f"uv audit exited 1 but reported zero findings (incomplete report): {proc.stderr.strip()}"
        )
    return findings


def _finding_key(f: AuditFinding) -> list[str]:
    return [f.kind, f.package, f.identifier]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--uv-bin", default="uv")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline and fail on all findings.")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON.")
    args = parser.parse_args()

    findings = run_uv_audit(args.root, uv_bin=args.uv_bin)

    if args.update_baseline:
        data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else {}
        data["uv_audit"] = [list(x) for x in sorted({tuple(_finding_key(f)) for f in findings})]
        args.baseline.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated uv_audit baseline with {len(data['uv_audit'])} entries in {args.baseline}.")
        return 0

    baseline_keys: set[tuple[str, str, str]] = set()
    if not args.no_baseline and args.baseline.is_file():
        raw = json.loads(args.baseline.read_text(encoding="utf-8")).get("uv_audit", [])
        baseline_keys = {(item[0], item[1], item[2]) for item in raw}

    new_findings = [f for f in findings if tuple(_finding_key(f)) not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"uv-audit: {len(new_findings)} new finding(s), {baselined_count} tracked in baseline "
        f"(total {len(findings)})."
    )
    for f in new_findings:
        ver = f"=={f.version}" if f.version else ""
        msg = f" - {f.summary}" if f.summary else ""
        print(f"AUDIT [{f.kind}] {f.package}{ver} {f.identifier}{msg}")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

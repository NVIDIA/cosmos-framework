# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Audit resolved PyPI package licenses across all tracked uv.lock files.

Hard-blocks (non-baselinable) strong copyleft / non-commercial licenses (GPL, AGPL,
SSPL, CC-BY-NC) and ratchet-tracks LGPL dependencies in oss_compliance_baseline.json
so no new copyleft or LGPL dependency can enter any lockfile silently.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")
PYPI_JSON_URL = "https://pypi.org/pypi/{name}/{version}/json"

_NON_BASELINABLE_RULES = frozenset({"disallowed-copyleft"})
_NVIDIA_RUNTIME_PREFIXES = ("nvidia-", "cuda-", "cupy-", "tensorrt", "pynvml", "nvtx")

_PERMISSIVE_RE = re.compile(
    r"(?i)\b(?:MIT|Apache|BSD|ISC|PSF|Python-2\.0|Zlib|Unlicense|0BSD|CC0|HPND|Artistic|WTFPL|Boost|BSL-1\.0|OpenMDW)\b"
)
_RUNTIME_EXCEPTION_RE = re.compile(r"(?i)\bWITH\s+[A-Za-z0-9._-]*exception")
_AGPL_RE = re.compile(r"(?i)(?:\bAGPL\b|Affero\s+General\s+Public)")
_GPL_RE = re.compile(r"(?i)(?:(?<![LA])GPL(?:[-_ ]?v?[123])?\b|GNU\s+General\s+Public\s+License)")
_LGPL_RE = re.compile(r"(?i)(?:\bLGPL(?:[-_ ]?v?[23])?\b|GNU\s+(?:Library\s+or\s+)?Lesser\s+General\s+Public)")
_SSPL_RE = re.compile(r"(?i)(?:\bSSPL\b|Server\s+Side\s+Public\s+License)")
_NC_RE = re.compile(r"(?i)(?:\bCC-BY-NC\b|\bNon[- ]?Commercial\b)")


@dataclass(frozen=True)
class LockfileLicenseFinding:
    lockfile: str
    rule: str
    package: str
    version: str
    license_summary: str


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_nvidia_runtime_pkg(name: str) -> bool:
    norm = normalize(name)
    return norm.startswith(_NVIDIA_RUNTIME_PREFIXES)


def _split_top_level_or(expr: str) -> list[str]:
    """Split a simple SPDX expression on top-level OR (respecting one level of parentheses)."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    tokens = re.split(r"(\s+OR\s+|\(|\))", expr)
    for tok in tokens:
        if tok == "(":
            depth += 1
            buf.append(tok)
        elif tok == ")":
            depth = max(0, depth - 1)
            buf.append(tok)
        elif depth == 0 and re.fullmatch(r"\s+OR\s+", tok):
            parts.append("".join(buf).strip(" ()"))
            buf = []
        else:
            buf.append(tok)
    if buf:
        parts.append("".join(buf).strip(" ()"))
    return [p for p in parts if p]


def _classify_single_clause(text: str) -> str | None:
    if not text.strip():
        return None
    if _AGPL_RE.search(text) or _SSPL_RE.search(text) or _NC_RE.search(text):
        return "disallowed-copyleft"
    if _GPL_RE.search(text) and not _RUNTIME_EXCEPTION_RE.search(text):
        # Ignore explanatory mentions like "GPL-compatible" in Python PSF license prose
        cleaned = re.sub(r"(?i)GPL[- ]compatible", "", text)
        if _GPL_RE.search(cleaned):
            return "disallowed-copyleft"
    if _LGPL_RE.search(text):
        return "lgpl-dependency"
    return None


def classify_pypi_metadata(name: str, info: dict) -> tuple[str | None, str]:
    """Classify a PyPI package ``info`` dict into ``(rule_or_None, summary)``."""
    if _is_nvidia_runtime_pkg(name):
        return None, "NVIDIA runtime"

    # 1. Prefer PEP 639 license_expression when present
    expr = (info.get("license_expression") or "").strip()
    if expr:
        branches = _split_top_level_or(expr)
        branch_classes = [_classify_single_clause(b) for b in branches]
        # If any OR-branch is permissive/clean (None), dual-licensing permits permissive use
        if any(cls is None for cls in branch_classes):
            return None, expr
        if "disallowed-copyleft" in branch_classes:
            return "disallowed-copyleft", expr
        if "lgpl-dependency" in branch_classes:
            return "lgpl-dependency", expr
        return None, expr

    # 2. Next inspect OSI License classifiers
    classifiers = [
        c.split("License :: ", 1)[1]
        for c in (info.get("classifiers") or [])
        if isinstance(c, str) and c.startswith("License :: ")
    ]
    if classifiers:
        permissive_found = any(_PERMISSIVE_RE.search(c) for c in classifiers)
        cls_results = [_classify_single_clause(c) for c in classifiers]
        if permissive_found and all(r != "disallowed-copyleft" for r in cls_results):
            return None, "; ".join(classifiers)
        # Dual-licensed packages often list both MIT/Apache/BSD and GPL/LGPL classifiers
        if permissive_found:
            return None, "; ".join(classifiers)
        if "disallowed-copyleft" in cls_results:
            return "disallowed-copyleft", "; ".join(classifiers)
        if "lgpl-dependency" in cls_results:
            return "lgpl-dependency", "; ".join(classifiers)
        return None, "; ".join(classifiers)

    # 3. Fallback to legacy free-form license field (first 300 chars to avoid giant prose false positives)
    raw_lic = (info.get("license") or "").strip()
    if raw_lic:
        snippet = " ".join(raw_lic.splitlines()[:8])[:300]
        if _PERMISSIVE_RE.search(snippet) and " OR " in snippet.upper():
            return None, snippet[:120]
        # Ignore full PSF license text that merely mentions GPL-compatibility
        if "PYTHON SOFTWARE FOUNDATION" in raw_lic.upper():
            return None, "PSF"
        cls = _classify_single_clause(snippet)
        return cls, snippet[:120]

    return None, "UNKNOWN"


def _tracked_lockfiles(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True, stderr=subprocess.DEVNULL)
        files = [root / rel for rel in out.splitlines() if rel]
    except (OSError, subprocess.CalledProcessError):
        files = sorted(p for p in root.rglob("uv.lock") if p.is_file() and ".git" not in p.parts)
    return sorted(p for p in files if p.is_file() and p.name == "uv.lock")


def collect_lockfile_packages(root: Path) -> dict[str, list[tuple[str, str]]]:
    """Return ``{relative_lockfile: [(name, version), ...]}`` for PyPI-sourced packages."""
    result: dict[str, list[tuple[str, str]]] = {}
    for path in _tracked_lockfiles(root):
        rel = path.relative_to(root).as_posix()
        lock = tomllib.loads(path.read_text(encoding="utf-8"))
        pkgs: list[tuple[str, str]] = []
        for pkg in lock.get("package", []):
            src = pkg.get("source", {})
            if not isinstance(src, dict):
                continue
            reg = str(src.get("registry", ""))
            if "pypi.org" not in reg:
                continue
            name = pkg.get("name")
            version = pkg.get("version")
            if isinstance(name, str) and isinstance(version, str):
                pkgs.append((normalize(name), version))
        result[rel] = sorted(set(pkgs))
    return result


def fetch_pypi_info(name: str, version: str, timeout: float = 15.0, retries: int = 3) -> dict:
    url = PYPI_JSON_URL.format(name=name, version=version)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cosmos-framework-license-audit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            info = data.get("info")
            if isinstance(info, dict):
                return info
            raise ValueError(f"Missing 'info' in PyPI response for {name}=={version}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed to query PyPI metadata for {name}=={version}: {last_err}") from last_err


def audit_lockfiles(
    root: Path,
    *,
    max_workers: int = 16,
    fetcher=fetch_pypi_info,
) -> tuple[list[LockfileLicenseFinding], int]:
    lock_map = collect_lockfile_packages(root)
    unique_pkgs = sorted({pkg for pkgs in lock_map.values() for pkg in pkgs})

    metadata_by_pkg: dict[tuple[str, str], dict] = {}
    errors: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(fetcher, name, ver): (name, ver) for name, ver in unique_pkgs}
        for fut in concurrent.futures.as_completed(future_map):
            key = future_map[fut]
            try:
                metadata_by_pkg[key] = fut.result()
            except Exception as exc:
                errors.append(f"{key[0]}=={key[1]}: {exc}")

    if errors:
        preview = "\n  ".join(errors[:10])
        raise RuntimeError(f"PyPI metadata fetch failed for {len(errors)} package(s):\n  {preview}")

    findings: list[LockfileLicenseFinding] = []
    for rel, pkgs in sorted(lock_map.items()):
        for name, ver in pkgs:
            rule, summary = classify_pypi_metadata(name, metadata_by_pkg[(name, ver)])
            if rule is not None:
                findings.append(
                    LockfileLicenseFinding(
                        lockfile=rel,
                        rule=rule,
                        package=name,
                        version=ver,
                        license_summary=summary,
                    )
                )

    findings.sort(key=lambda f: (f.lockfile, f.rule, f.package, f.version))
    return findings, len(unique_pkgs)


def _finding_key(f: LockfileLicenseFinding) -> tuple[str, str, str]:
    return (f.lockfile, f.rule, f.package)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline and fail on all findings.")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON.")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    findings, pkg_count = audit_lockfiles(args.root, max_workers=args.workers)

    if args.update_baseline:
        non_baselinable = [f for f in findings if f.rule in _NON_BASELINABLE_RULES]
        if non_baselinable:
            for f in non_baselinable:
                print(
                    f"LICENSE {f.lockfile} [{f.rule}] (non-baselinable): {f.package}=={f.version} ({f.license_summary})"
                )
            return 1
        data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else {}
        data["lockfile_licenses"] = [list(k) for k in sorted({_finding_key(f) for f in findings})]
        args.baseline.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"Updated lockfile_licenses baseline with {len(data['lockfile_licenses'])} entries "
            f"(scanned {pkg_count} unique PyPI packages)."
        )
        return 0

    baseline_keys: set[tuple[str, str, str]] = set()
    if not args.no_baseline and args.baseline.is_file():
        raw = json.loads(args.baseline.read_text(encoding="utf-8")).get("lockfile_licenses", [])
        baseline_keys = {(item[0], item[1], item[2]) for item in raw if item[1] not in _NON_BASELINABLE_RULES}

    new_findings = [f for f in findings if f.rule in _NON_BASELINABLE_RULES or _finding_key(f) not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"lockfile-licenses: scanned {pkg_count} unique PyPI package(s); "
        f"{len(new_findings)} new finding(s), {baselined_count} tracked in baseline (total {len(findings)})."
    )
    for f in new_findings:
        print(f"LICENSE {f.lockfile} [{f.rule}]: {f.package}=={f.version} ({f.license_summary})")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

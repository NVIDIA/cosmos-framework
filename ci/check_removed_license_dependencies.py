# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Catch regressions in license-audited dependency removals, tracked LGPL dependencies, and unapproved git sources."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")
HYGIENE_RULES = Path(__file__).with_name("public_hygiene_rules.json")

# Hard-banned copyleft/restricted packages (GPL/AGPL/non-commercial removals); cannot be baselined.
REMOVED = {"plyfile", "pyyaml-include", "polygon3", "distance", "levenshtein", "unidecode", "pymupdf"}

# LGPL packages tracked via ratchet baseline so no new lockfile or dependency can introduce one silently.
TRACKED_LGPL = {"frozendict", "psycopg2-binary", "pynput", "python-xlib", "chardet"}

_NON_BASELINABLE_PREFIXES = ("removed-dependency:",)


def _load_approved_git_owners() -> frozenset[str]:
    """Read approved GitHub dependency owners from public_hygiene_rules.json as the single source of truth."""
    data = json.loads(HYGIENE_RULES.read_text(encoding="utf-8"))
    for rule in data.get("rules", []):
        if rule.get("id") == "dependency-source" and isinstance(rule.get("approved_owners"), list):
            return frozenset(owner.casefold() for owner in rule["approved_owners"])
    raise RuntimeError(f"Missing dependency-source.approved_owners in {HYGIENE_RULES}")


APPROVED_GIT_OWNERS = _load_approved_git_owners()
_GITHUB_GIT_RE = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", re.IGNORECASE)
_GITHUB_REPO_SOURCE_RE = re.compile(
    r"(?:"
    r"git\+https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)"
    r"|https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)\.git"
    r"|https?://codeload\.github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)"
    r")",
    re.IGNORECASE,
)
_PIP_INSTALL_RE = re.compile(r"(?:^|[\s;&|])(?:uv\s+)?(?:python3?(?:\.\d+)?\s+-m\s+)?pip3?\s+install\b([^\n;&|]+)")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)")
_DOCKER_SKIP_PREFIXES = (".agents/skills/evaluation/cosmos3/reasoner/vlmevalkit/",)


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_non_baselinable(violation: str) -> bool:
    return violation.startswith(_NON_BASELINABLE_PREFIXES)


def _extract_pyproject_dep_names(data: dict) -> set[str]:
    raw_specs: list[str] = []
    project = data.get("project", {})
    if isinstance(project, dict):
        deps = project.get("dependencies", [])
        if isinstance(deps, list):
            raw_specs.extend(d for d in deps if isinstance(d, str))
        opt = project.get("optional-dependencies", {})
        if isinstance(opt, dict):
            for group_deps in opt.values():
                if isinstance(group_deps, list):
                    raw_specs.extend(d for d in group_deps if isinstance(d, str))
    dep_groups = data.get("dependency-groups", {})
    if isinstance(dep_groups, dict):
        for group_deps in dep_groups.values():
            if isinstance(group_deps, list):
                raw_specs.extend(d for d in group_deps if isinstance(d, str))

    names: set[str] = set()
    for spec in raw_specs:
        m = _REQ_NAME_RE.match(spec)
        if m:
            names.add(normalize(m.group(1)))
    return names


def _is_dockerfile(path: Path) -> bool:
    lower = path.name.lower()
    return lower == "dockerfile" or lower.startswith("dockerfile.") or lower.endswith(".dockerfile")


def _extract_pip_install_pkg_names(text: str) -> set[str]:
    # Drop full-line `#` comments before joining backslash-continued lines so commented-out installs never match.
    non_comment = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    joined = re.sub(r"\\\r?\n", " ", non_comment)
    names: set[str] = set()
    for m in _PIP_INSTALL_RE.finditer(joined):
        # Strip trailing shell comments (e.g. `uv pip install numpy  # for distance computation`).
        args_str = re.split(r"(?:^|\s)#", m.group(1), maxsplit=1)[0]
        skip_next = False
        for raw_tok in args_str.split():
            tok = raw_tok.strip("\"'")
            if tok.startswith("#"):
                break
            if skip_next:
                skip_next = False
                continue
            if tok in {
                "-r",
                "--requirement",
                "-c",
                "--constraint",
                "-i",
                "--index-url",
                "--extra-index-url",
                "--python",
                "--overrides",
                "-e",
                "--editable",
                "-f",
                "--find-links",
                "-t",
                "--target",
            }:
                skip_next = True
                continue
            if not tok or tok.startswith("-") or tok.startswith("$") or "://" in tok or "/" in tok:
                continue
            req = _REQ_NAME_RE.match(tok)
            if req:
                names.add(normalize(req.group(1)))
    return names


def _tracked_files(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True, stderr=subprocess.DEVNULL)
        return [root / rel for rel in out.splitlines() if rel]
    except (OSError, subprocess.CalledProcessError):
        return sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)


def scan_dependencies(root: Path) -> list[tuple[str, str]]:
    """Return sorted list of ``(relative_path, violation_id)`` tuples."""
    findings: list[tuple[str, str]] = []
    tracked = _tracked_files(root)

    for path in tracked:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        name = path.name

        if name == "uv.lock":
            lock = tomllib.loads(path.read_text(encoding="utf-8"))
            pkg_names = {normalize(pkg["name"]) for pkg in lock.get("package", [])}
            for banned in sorted(pkg_names & REMOVED):
                findings.append((rel, f"removed-dependency:{banned}"))
            for lgpl_pkg in sorted(pkg_names & TRACKED_LGPL):
                findings.append((rel, f"lgpl-dependency:{lgpl_pkg}"))
        elif name.startswith("requirements") and name.endswith(".txt"):
            names: set[str] = set()
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = _REQ_NAME_RE.match(line)
                if m:
                    names.add(normalize(m.group(1)))
            for banned in sorted(names & REMOVED):
                findings.append((rel, f"removed-dependency:{banned}"))
        elif name == "pyproject.toml":
            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            declared = _extract_pyproject_dep_names(data)
            for banned in sorted(declared & REMOVED):
                findings.append((rel, f"removed-dependency:{banned}"))
            uv_sources = data.get("tool", {}).get("uv", {}).get("sources", {})
            if isinstance(uv_sources, dict):
                for dep, spec in uv_sources.items():
                    entries = spec if isinstance(spec, list) else [spec]
                    for entry in entries:
                        if isinstance(entry, dict) and isinstance(entry.get("git"), str):
                            m = _GITHUB_GIT_RE.search(entry["git"])
                            if m and m.group(1).casefold() not in APPROVED_GIT_OWNERS:
                                findings.append((rel, f"unapproved-git-source:{dep}:{m.group(1)}"))
        elif (_is_dockerfile(path) or path.suffix == ".sh") and not rel.startswith(_DOCKER_SKIP_PREFIXES):
            text = path.read_text(encoding="utf-8", errors="ignore")
            installed = _extract_pip_install_pkg_names(text)
            for banned in sorted(installed & REMOVED):
                findings.append((rel, f"removed-dependency:{banned}"))
            for m in _GITHUB_REPO_SOURCE_RE.finditer(text):
                owner = m.group(1) or m.group(3) or m.group(5)
                repo = (m.group(2) or m.group(4) or m.group(6) or "").removesuffix(".git")
                if owner and owner.casefold() not in APPROVED_GIT_OWNERS:
                    findings.append((rel, f"unapproved-git-source:{repo}:{owner}"))

    return sorted(set(findings))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline and fail on all findings.")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON.")
    args = parser.parse_args()

    findings = scan_dependencies(args.root)

    if args.update_baseline:
        non_baselinable = [item for item in findings if _is_non_baselinable(item[1])]
        if non_baselinable:
            for rel, violation in non_baselinable:
                print(f"DEPENDENCY {rel}: {violation} (non-baselinable)")
            return 1
        data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else {}
        data["removed_license_dependencies"] = [list(x) for x in findings]
        args.baseline.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated removed_license_dependencies baseline with {len(findings)} entries in {args.baseline}.")
        return 0

    baseline_keys: set[tuple[str, str]] = set()
    if not args.no_baseline and args.baseline.is_file():
        raw = json.loads(args.baseline.read_text(encoding="utf-8")).get("removed_license_dependencies", [])
        baseline_keys = {(item[0], item[1]) for item in raw if not _is_non_baselinable(item[1])}

    new_findings = [item for item in findings if _is_non_baselinable(item[1]) or item not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"removed-license-dependencies: {len(new_findings)} new finding(s), {baselined_count} tracked in baseline "
        f"(total {len(findings)})."
    )
    for rel, violation in new_findings:
        print(f"DEPENDENCY {rel}: {violation}")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

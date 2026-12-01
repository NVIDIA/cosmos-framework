#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify an overlay without inheriting every base-image metadata defect.

The Dynamo runtime intentionally removes some distributions after installing
vLLM.  A global ``pip check`` therefore cannot distinguish those inherited
omissions from dependency defects introduced by the Cosmos3 Omni overlay.
This helper records the inherited state, rejects new global defects, validates
the base image's explicit uv overrides, preserves selected base distributions,
and independently requires the effective dependency closure rooted at
vLLM-Omni to be satisfied.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
from typing import Iterable, Mapping, Sequence

try:
    from packaging.markers import default_environment
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion
except ModuleNotFoundError:  # pragma: no cover - Dynamo provides packaging
    from pip._vendor.packaging.markers import default_environment
    from pip._vendor.packaging.requirements import InvalidRequirement, Requirement
    from pip._vendor.packaging.utils import canonicalize_name
    from pip._vendor.packaging.version import InvalidVersion


SCHEMA_VERSION = 2


@dataclass(frozen=True)
class DistributionInfo:
    """The installed metadata needed for dependency validation."""

    name: str
    version: str
    requirements: tuple[str, ...] = ()
    provided_extras: frozenset[str] = frozenset()
    requires_python: str = ""

    @property
    def canonical_name(self) -> str:
        return canonicalize_name(self.name)


def discover_environment() -> dict[str, DistributionInfo]:
    """Return the active distribution for every normalized project name."""

    environment: dict[str, DistributionInfo] = {}
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        canonical_name = canonicalize_name(name)
        # importlib.metadata follows sys.path order. Preserve its first result,
        # which is also what version()/distribution() expose to the runtime.
        if canonical_name in environment:
            continue
        extras = distribution.metadata.get_all("Provides-Extra") or ()
        environment[canonical_name] = DistributionInfo(
            name=name,
            version=distribution.version,
            requirements=tuple(distribution.requires or ()),
            provided_extras=frozenset(canonicalize_name(extra) for extra in extras),
            requires_python=str(distribution.metadata.get("Requires-Python") or ""),
        )
    return environment


def runtime_identity() -> dict[str, str]:
    marker_environment = default_environment()
    return {
        "implementation": marker_environment["implementation_name"],
        "machine": platform.machine(),
        "platform": sys.platform,
        "python": platform.python_version(),
    }


def _issue(
    owner: DistributionInfo | None,
    *,
    dependency: str,
    requirement: str,
    reason: str,
    installed_version: str | None = None,
    active_extras: Iterable[str] = (),
) -> dict[str, object]:
    return {
        "active_extras": sorted(canonicalize_name(extra) for extra in active_extras),
        "dependency": canonicalize_name(dependency) if dependency else "",
        "installed_version": installed_version,
        "owner": owner.canonical_name if owner is not None else "<root>",
        "owner_contract": _distribution_contract(owner) if owner is not None else "",
        "owner_version": owner.version if owner is not None else "",
        "reason": reason,
        "requirement": requirement,
    }


def _normalized_requirement(raw_requirement: str) -> dict[str, object]:
    try:
        requirement = Requirement(raw_requirement)
    except InvalidRequirement:
        return {"invalid": raw_requirement}
    return {
        "dependency": canonicalize_name(requirement.name),
        "extras": sorted(canonicalize_name(extra) for extra in requirement.extras),
        "marker": str(requirement.marker or ""),
        "specifier": str(requirement.specifier),
        "url": requirement.url or "",
    }


def _distribution_contract(distribution: DistributionInfo) -> str:
    document = {
        "name": distribution.canonical_name,
        "provided_extras": sorted(distribution.provided_extras),
        "requirements": sorted(
            (_normalized_requirement(raw) for raw in distribution.requirements),
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        ),
        "requires_python": distribution.requires_python,
        "version": distribution.version,
    }
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _marker_applies(
    requirement: Requirement,
    marker_environment: Mapping[str, str],
    active_extras: Iterable[str],
) -> bool:
    if requirement.marker is None:
        return True
    # Base requirements are evaluated with an empty ``extra``. Selected extras
    # add contexts; their dependency sets are the union of all active contexts.
    contexts = {"", *(canonicalize_name(extra) for extra in active_extras)}
    return any(
        requirement.marker.evaluate(
            environment={**marker_environment, "extra": selected_extra}
        )
        for selected_extra in contexts
    )


def _active_requirements(
    owner: DistributionInfo,
    marker_environment: Mapping[str, str],
    active_extras: Iterable[str],
) -> tuple[list[Requirement], list[dict[str, object]]]:
    parsed: list[Requirement] = []
    issues: list[dict[str, object]] = []
    for raw_requirement in owner.requirements:
        try:
            requirement = Requirement(raw_requirement)
        except InvalidRequirement:
            issues.append(
                _issue(
                    owner,
                    dependency="",
                    requirement=raw_requirement,
                    reason="invalid-requirement",
                    active_extras=active_extras,
                )
            )
            continue
        try:
            applies = _marker_applies(
                requirement, marker_environment, active_extras
            )
        except Exception as error:  # malformed third-party marker metadata
            issues.append(
                _issue(
                    owner,
                    dependency=requirement.name,
                    requirement=str(requirement),
                    reason=f"invalid-marker:{type(error).__name__}",
                    active_extras=active_extras,
                )
            )
            continue
        if applies:
            parsed.append(requirement)
    return parsed, issues


def _requirement_issues(
    owner: DistributionInfo | None,
    requirement: Requirement,
    environment: Mapping[str, DistributionInfo],
    active_extras: Iterable[str],
    overrides: Mapping[str, Requirement] | None = None,
) -> list[dict[str, object]]:
    dependency_name = canonicalize_name(requirement.name)
    effective_requirement = (overrides or {}).get(dependency_name, requirement)
    installed = environment.get(dependency_name)
    if installed is None:
        return [
            _issue(
                owner,
                dependency=dependency_name,
                requirement=str(effective_requirement),
                reason="missing-distribution",
                active_extras=active_extras,
            )
        ]

    issues: list[dict[str, object]] = []
    if effective_requirement.url:
        issues.append(
            _issue(
                owner,
                dependency=dependency_name,
                requirement=str(effective_requirement),
                reason="direct-url-origin-unverified",
                installed_version=installed.version,
                active_extras=active_extras,
            )
        )
    if effective_requirement.specifier:
        try:
            satisfies = effective_requirement.specifier.contains(
                installed.version, prereleases=True
            )
        except InvalidVersion:
            satisfies = False
        if not satisfies:
            issues.append(
                _issue(
                    owner,
                    dependency=dependency_name,
                    requirement=str(effective_requirement),
                    reason="version-mismatch",
                    installed_version=installed.version,
                    active_extras=active_extras,
                )
            )

    requested_extras = {
        canonicalize_name(extra)
        for extra in {*requirement.extras, *effective_requirement.extras}
    }
    missing_extras = sorted(requested_extras - installed.provided_extras)
    for missing_extra in missing_extras:
        issues.append(
            _issue(
                owner,
                dependency=dependency_name,
                requirement=str(requirement),
                reason=f"missing-extra:{missing_extra}",
                installed_version=installed.version,
                active_extras=active_extras,
            )
        )
    return issues


def _sort_issues(
    issues: Iterable[dict[str, object]],
) -> list[dict[str, object]]:
    return sorted(
        issues,
        key=lambda issue: json.dumps(issue, sort_keys=True, separators=(",", ":")),
    )


def global_unsatisfied(
    environment: Mapping[str, DistributionInfo],
    marker_environment: Mapping[str, str] | None = None,
    overrides: Mapping[str, Requirement] | None = None,
) -> list[dict[str, object]]:
    """Return the normalized equivalent of all active ``pip check`` edges."""

    marker_environment = marker_environment or default_environment()
    issues: list[dict[str, object]] = []
    for owner in sorted(environment.values(), key=lambda item: item.canonical_name):
        requirements, metadata_issues = _active_requirements(
            owner, marker_environment, ()
        )
        issues.extend(metadata_issues)
        for requirement in requirements:
            issues.extend(
                _requirement_issues(
                    owner, requirement, environment, (), overrides
                )
            )
    return _sort_issues(issues)


def verify_closure(
    root: str,
    environment: Mapping[str, DistributionInfo],
    marker_environment: Mapping[str, str] | None = None,
    overrides: Mapping[str, Requirement] | None = None,
) -> dict[str, object]:
    """Verify every active dependency transitively reachable from ``root``."""

    marker_environment = marker_environment or default_environment()
    try:
        root_requirement = Requirement(root)
    except InvalidRequirement as error:
        raise ValueError(f"invalid closure root {root!r}: {error}") from error

    # The command-line root is an explicit contract and cannot be weakened by
    # an environment override. Overrides apply only to dependency edges, which
    # matches uv's use of an override requirements file during resolution.
    issues = _requirement_issues(None, root_requirement, environment, ())
    root_name = canonicalize_name(root_requirement.name)
    root_distribution = environment.get(root_name)
    if root_distribution is None:
        return {
            "distributions": [],
            "requirements_checked": 1,
            "root": str(root_requirement),
            "unsatisfied": _sort_issues(issues),
        }

    root_extras = {
        canonicalize_name(extra) for extra in root_requirement.extras
    }
    extras_by_name: dict[str, set[str]] = {root_name: root_extras}
    processed_extras: dict[str, frozenset[str]] = {}
    queue = [root_name]

    # Reach a fixed point over requested extras. A dependency may first be
    # reached plainly and later as ``package[extra]``; reprocess it whenever
    # its union of requested extras grows so newly active marker edges appear.
    while queue:
        owner_name = queue.pop(0)
        active_extras = frozenset(extras_by_name[owner_name])
        if processed_extras.get(owner_name) == active_extras:
            continue
        processed_extras[owner_name] = active_extras
        owner = environment[owner_name]
        requirements, _ = _active_requirements(
            owner, marker_environment, active_extras
        )
        for requirement in requirements:
            dependency_name = canonicalize_name(requirement.name)
            if dependency_name not in environment:
                continue
            dependency_extras = {
                canonicalize_name(extra) for extra in requirement.extras
            }
            if dependency_name not in extras_by_name:
                extras_by_name[dependency_name] = dependency_extras
                queue.append(dependency_name)
                continue
            combined = extras_by_name[dependency_name] | dependency_extras
            if combined != extras_by_name[dependency_name]:
                extras_by_name[dependency_name] = combined
                queue.append(dependency_name)

    distributions: list[dict[str, object]] = []
    requirements_checked = 1
    for owner_name in sorted(extras_by_name):
        owner = environment[owner_name]
        active_extras = frozenset(extras_by_name[owner_name])
        distributions.append(
            {
                "active_extras": sorted(active_extras),
                "name": owner.canonical_name,
                "version": owner.version,
            }
        )
        requirements, metadata_issues = _active_requirements(
            owner, marker_environment, active_extras
        )
        issues.extend(metadata_issues)
        requirements_checked += len(requirements) + len(metadata_issues)
        for requirement in requirements:
            issues.extend(
                _requirement_issues(
                    owner,
                    requirement,
                    environment,
                    active_extras,
                    overrides,
                )
            )

    return {
        "distributions": distributions,
        "requirements_checked": requirements_checked,
        "root": str(root_requirement),
        "unsatisfied": _sort_issues(issues),
    }


def _issue_keys(issues: Sequence[dict[str, object]]) -> set[str]:
    return {
        json.dumps(issue, sort_keys=True, separators=(",", ":"))
        for issue in issues
    }


def _select_issues(
    issues: Sequence[dict[str, object]], keys: set[str]
) -> list[dict[str, object]]:
    return _sort_issues(
        issue
        for issue in issues
        if json.dumps(issue, sort_keys=True, separators=(",", ":")) in keys
    )


def _fingerprint(issues: Sequence[dict[str, object]]) -> str:
    payload = json.dumps(
        list(issues), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_overrides(
    path: Path | None,
    marker_environment: Mapping[str, str] | None = None,
) -> tuple[dict[str, Requirement], dict[str, object]]:
    """Load the active subset of a strict uv override requirements file."""

    if path is None:
        return {}, {"requirements": [], "sha256": ""}
    path = path.resolve()
    if not path.is_file():
        raise RuntimeError(f"dependency override file is missing: {path}")
    marker_environment = marker_environment or default_environment()
    overrides: dict[str, Requirement] = {}
    normalized: list[str] = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Requirements files allow comments after whitespace. A URL fragment
        # without preceding whitespace remains part of the requirement.
        line = line.split(" #", 1)[0].rstrip()
        if line.startswith("-"):
            raise RuntimeError(
                f"unsupported directive in dependency override file "
                f"{path}:{line_number}: {line}"
            )
        try:
            requirement = Requirement(line)
        except InvalidRequirement as error:
            raise RuntimeError(
                f"invalid dependency override {path}:{line_number}: {line}"
            ) from error
        name = canonicalize_name(requirement.name)
        if requirement.url or requirement.extras or not requirement.specifier:
            raise RuntimeError(
                "dependency override must contain a version specifier without "
                f"extras or a direct URL: {requirement}"
            )
        if requirement.marker is not None and not requirement.marker.evaluate(
            environment={**marker_environment, "extra": ""}
        ):
            continue
        if name in overrides:
            raise RuntimeError(f"duplicate active dependency override for {name}")
        overrides[name] = requirement
        normalized.append(str(requirement))
    normalized.sort()
    return overrides, {
        "requirements": normalized,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def preserved_versions(
    environment: Mapping[str, DistributionInfo], names: Sequence[str]
) -> dict[str, str]:
    preserved: dict[str, str] = {}
    for raw_name in names:
        name = canonicalize_name(raw_name)
        if name in preserved:
            raise RuntimeError(f"duplicate preserved distribution: {name}")
        distribution = environment.get(name)
        if distribution is None:
            raise RuntimeError(f"preserved distribution is missing: {name}")
        preserved[name] = distribution.version
    return dict(sorted(preserved.items()))


def snapshot(
    output: Path,
    overrides_path: Path | None = None,
    preserve: Sequence[str] = (),
) -> dict[str, object]:
    environment = discover_environment()
    overrides, override_contract = load_overrides(overrides_path)
    unsatisfied = global_unsatisfied(environment, overrides=overrides)
    document: dict[str, object] = {
        "environment": runtime_identity(),
        "global_unsatisfied": unsatisfied,
        "global_unsatisfied_fingerprint": _fingerprint(unsatisfied),
        "mode": "snapshot",
        "overrides": override_contract,
        "preserved_versions": preserved_versions(environment, preserve),
        "schema_version": SCHEMA_VERSION,
    }
    write_json(output, document)
    return document


def verify(
    baseline_path: Path,
    root: str,
    output: Path,
    required_absent: Sequence[str] = (),
    overrides_path: Path | None = None,
) -> dict[str, object]:
    baseline = json.loads(baseline_path.read_text())
    if baseline.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("unsupported dependency baseline schema")
    if baseline.get("mode") != "snapshot":
        raise RuntimeError("dependency baseline was not produced in snapshot mode")
    baseline_issues = baseline.get("global_unsatisfied")
    if not isinstance(baseline_issues, list):
        raise RuntimeError("dependency baseline has no normalized issue list")
    if baseline.get("global_unsatisfied_fingerprint") != _fingerprint(
        baseline_issues
    ):
        raise RuntimeError("dependency baseline fingerprint differs from its issues")
    current_identity = runtime_identity()
    if baseline.get("environment") != current_identity:
        raise RuntimeError("dependency baseline was captured in a different runtime")

    environment = discover_environment()
    overrides, override_contract = load_overrides(overrides_path)
    baseline_override_contract = baseline.get(
        "overrides", {"requirements": [], "sha256": ""}
    )
    if baseline_override_contract != override_contract:
        raise RuntimeError("dependency override contract changed after snapshot")
    expected_preserved = baseline.get("preserved_versions", {})
    if not isinstance(expected_preserved, dict):
        raise RuntimeError("dependency baseline has invalid preserved versions")
    actual_preserved = {
        name: environment[name].version if name in environment else None
        for name in sorted(expected_preserved)
    }
    changed_preserved = [
        {
            "actual": actual_preserved[name],
            "expected": expected_preserved[name],
            "name": name,
        }
        for name in sorted(expected_preserved)
        if actual_preserved[name] != expected_preserved[name]
    ]
    post_issues = global_unsatisfied(environment, overrides=overrides)
    baseline_keys = _issue_keys(baseline_issues)
    post_keys = _issue_keys(post_issues)
    new_keys = post_keys - baseline_keys
    resolved_keys = baseline_keys - post_keys
    closure = verify_closure(root, environment, overrides=overrides)
    new_issues = _select_issues(post_issues, new_keys)
    required_absent_names = sorted(
        {canonicalize_name(name) for name in required_absent}
    )
    unexpectedly_present = [
        {
            "name": name,
            "version": environment[name].version,
        }
        for name in required_absent_names
        if name in environment
    ]

    document: dict[str, object] = {
        "baseline": {
            "environment": baseline.get("environment", {}),
            "global_unsatisfied": baseline_issues,
            "global_unsatisfied_fingerprint": baseline[
                "global_unsatisfied_fingerprint"
            ],
        },
        "closure": closure,
        "mode": "verify",
        "overrides": override_contract,
        "post_install": {
            "environment": current_identity,
            "global_unsatisfied": post_issues,
            "new_global_unsatisfied": new_issues,
            "resolved_global_unsatisfied": _select_issues(
                baseline_issues, resolved_keys
            ),
        },
        "required_absent": {
            "names": required_absent_names,
            "unexpectedly_present": unexpectedly_present,
        },
        "preserved_versions": {
            "actual": actual_preserved,
            "changed": changed_preserved,
            "expected": expected_preserved,
        },
        "schema_version": SCHEMA_VERSION,
        "status": (
            "verified"
            if (
                not new_issues
                and not closure["unsatisfied"]
                and not unexpectedly_present
                and not changed_preserved
            )
            else "failed"
        ),
    }
    write_json(output, document)
    return document


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    snapshot_parser = subparsers.add_parser("snapshot")
    snapshot_parser.add_argument("--output", type=Path, required=True)
    snapshot_parser.add_argument("--overrides", type=Path)
    snapshot_parser.add_argument("--preserve", action="append", default=[])

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--baseline", type=Path, required=True)
    verify_parser.add_argument("--root", required=True)
    verify_parser.add_argument(
        "--require-absent", action="append", default=[]
    )
    verify_parser.add_argument("--overrides", type=Path)
    verify_parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "snapshot":
        document = snapshot(
            args.output,
            overrides_path=args.overrides,
            preserve=args.preserve,
        )
        print(
            json.dumps(
                {
                    "global_unsatisfied": len(document["global_unsatisfied"]),
                    "mode": "snapshot",
                    "status": "recorded",
                },
                sort_keys=True,
            )
        )
        return 0

    document = verify(
        args.baseline,
        args.root,
        args.output,
        required_absent=args.require_absent,
        overrides_path=args.overrides,
    )
    closure = document["closure"]
    post_install = document["post_install"]
    summary = {
        "closure_unsatisfied": len(closure["unsatisfied"]),
        "new_global_unsatisfied": len(
            post_install["new_global_unsatisfied"]
        ),
        "unexpectedly_present": len(
            document["required_absent"]["unexpectedly_present"]
        ),
        "root": closure["root"],
        "preserved_changed": len(document["preserved_versions"]["changed"]),
        "status": document["status"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if document["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Ordered generator request catalog shared by all generator runners."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from examples import action, i2v, multiview, policy_droid, t2i, t2v, transfer, v2v


# A callable request is built only when its case is selected (multiview reads
# its fixture from Git LFS).
GeneratorRequest = dict[str, Any] | Callable[[], dict[str, Any]]
GeneratorCases = Mapping[str, GeneratorRequest]

DEFAULT_CASE_ID = "t2v"
GENERATOR_RESOLUTION_TIERS = ("480", "720")

GENERATOR_CASE_GROUPS: dict[str, GeneratorCases] = {
    "t2v": t2v.CASES,
    "t2i": t2i.CASES,
    "i2v": i2v.CASES,
    "v2v": v2v.CASES,
    "action": action.CASES,
    "transfer": transfer.CASES,
}


def build_generator_catalog(
    case_groups: Iterable[tuple[str, GeneratorCases]],
) -> dict[str, GeneratorRequest]:
    """Flatten ordered case groups, rejecting duplicate stable case IDs."""

    catalog: dict[str, GeneratorRequest] = {}
    owners: dict[str, str] = {}
    for group_name, cases in case_groups:
        for case_id, request in cases.items():
            if case_id in catalog:
                raise ValueError(
                    f"Duplicate generator case ID {case_id!r} in groups "
                    f"{owners[case_id]!r} and {group_name!r}"
                )
            catalog[case_id] = request
            owners[case_id] = group_name
    return catalog


GENERATOR_CASES = build_generator_catalog(GENERATOR_CASE_GROUPS.items())

_FOUR_STEP_SAMPLING_CONTROLS = {
    "num_inference_steps",
    "guidance_scale",
    "flow_shift",
}
EXPLICIT_ONLY_GENERATOR_CASES: dict[str, GeneratorRequest] = {
    "edge-droid": policy_droid.REQUEST,
    "nano-droid": policy_droid.REQUEST,
    "t2i-4step": {
        key: value
        for key, value in GENERATOR_CASES["t2i"].items()
        if key not in _FOUR_STEP_SAMPLING_CONTROLS
    },
    "i2v-4step": {
        key: value
        for key, value in GENERATOR_CASES["i2v"].items()
        if key not in _FOUR_STEP_SAMPLING_CONTROLS
    },
    multiview.CASE_ID: multiview.camera_request,
    multiview.LIDAR_CASE_ID: multiview.lidar_request,
}
# Per-case HTTP timeouts; other cases use the runner default.
GENERATOR_CASE_TIMEOUT_SECONDS: dict[str, float] = {
    multiview.CASE_ID: multiview.TIMEOUT_SECONDS,
    multiview.LIDAR_CASE_ID: multiview.TIMEOUT_SECONDS,
}
SELECTABLE_GENERATOR_CASES = build_generator_catalog(
    (
        ("base", GENERATOR_CASES),
        ("explicit-only", EXPLICIT_ONLY_GENERATOR_CASES),
    )
)

if DEFAULT_CASE_ID not in GENERATOR_CASES:
    raise ValueError(
        f"Default generator case {DEFAULT_CASE_ID!r} is not registered"
    )

GENERATOR_GROUP_ALIASES: dict[str, str] = {
    alias: group_name
    for group_name in GENERATOR_CASE_GROUPS
    for alias in (
        group_name,
        f"{group_name}.py",
        f"examples/{group_name}.py",
    )
}


def select_generator_cases(
    selector: str | None,
    *,
    resolution: str = "480",
) -> list[tuple[str, GeneratorRequest]]:
    """Resolve a selector and apply one output-resolution tier."""

    if selector is None or selector == "":
        selector = DEFAULT_CASE_ID

    if selector == "all":
        selected = GENERATOR_CASES.items()
    elif selector in SELECTABLE_GENERATOR_CASES:
        selected = ((selector, SELECTABLE_GENERATOR_CASES[selector]),)
    elif selector in GENERATOR_GROUP_ALIASES:
        selected = GENERATOR_CASE_GROUPS[
            GENERATOR_GROUP_ALIASES[selector]
        ].items()
    else:
        raise ValueError(
            f"Unknown generator selector {selector!r}; choose a case ID, "
            "registered example file, or 'all'"
        )

    if resolution not in GENERATOR_RESOLUTION_TIERS:
        raise ValueError(
            f"Unknown Generator resolution {resolution!r}; choose "
            f"{' or '.join(GENERATOR_RESOLUTION_TIERS)}"
        )

    cases = []
    for case_id, request in selected:
        effective_request = (request() if callable(request) else request).copy()
        request_resolution = effective_request.get("resolution")
        if request_resolution is not None:
            _, separator, aspect = request_resolution.partition("_")
            effective_request["resolution"] = (
                resolution + separator + aspect
            )
        cases.append((case_id, effective_request))
    return cases

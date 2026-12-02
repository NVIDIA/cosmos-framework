# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Ordered generator request catalog shared by all generator runners."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import partial
from operator import getitem
from typing import Any

from examples import action, i2v, multiview, t2i, t2v, transfer, v2v
from examples.common import ExampleRequest, LocalMediaRequests


# A callable request is built only when its case is selected (multiview reads
# its fixture from Git LFS).
GeneratorRequest = ExampleRequest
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
        for case_id in cases:
            if case_id in catalog:
                raise ValueError(
                    f"Duplicate generator case ID {case_id!r} in groups "
                    f"{owners[case_id]!r} and {group_name!r}"
                )
            if isinstance(cases, LocalMediaRequests):
                catalog[case_id] = partial(getitem, cases, case_id)
            else:
                catalog[case_id] = cases[case_id]
            owners[case_id] = group_name
    return catalog


GENERATOR_CASES = build_generator_catalog(GENERATOR_CASE_GROUPS.items())

_FOUR_STEP_SAMPLING_CONTROLS = {
    "num_inference_steps",
    "guidance_scale",
    "flow_shift",
}


def _droid_request() -> dict[str, Any]:
    from examples.policy_droid import REQUEST

    return REQUEST


def _four_step_request(cases: Mapping[str, dict], case: str) -> dict[str, Any]:
    return {
        key: value for key, value in cases[case].items()
        if key not in _FOUR_STEP_SAMPLING_CONTROLS
    }


EXPLICIT_ONLY_GENERATOR_CASES: dict[str, GeneratorRequest] = {
    "edge-droid": _droid_request,
    "nano-droid": _droid_request,
    "t2i-4step": partial(_four_step_request, t2i.CASES, "t2i"),
    "i2v-4step": partial(_four_step_request, i2v.CASES, "i2v"),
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


def select_generator_case_ids(selector: str | None) -> tuple[str, ...]:
    """Select case IDs without opening any of their local inputs."""
    selector = selector or DEFAULT_CASE_ID
    if selector == "all":
        return tuple(GENERATOR_CASES)
    if selector in SELECTABLE_GENERATOR_CASES:
        return (selector,)
    if selector in GENERATOR_GROUP_ALIASES:
        return tuple(GENERATOR_CASE_GROUPS[GENERATOR_GROUP_ALIASES[selector]])
    raise ValueError(
        f"Unknown generator selector {selector!r}; choose a case ID, "
        "registered example file, or 'all'"
    )


def build_generator_request(case_id: str, resolution: str) -> dict[str, Any]:
    if resolution not in GENERATOR_RESOLUTION_TIERS:
        raise ValueError(
            f"Unknown Generator resolution {resolution!r}; choose "
            f"{' or '.join(GENERATOR_RESOLUTION_TIERS)}"
        )
    source = SELECTABLE_GENERATOR_CASES[case_id]
    request = (source() if callable(source) else source).copy()
    if request.get("resolution") is not None:
        _, separator, aspect = request["resolution"].partition("_")
        request["resolution"] = resolution + separator + aspect
    return request


def select_generator_cases(
    selector: str | None,
    *,
    resolution: str = "480",
) -> list[tuple[str, dict[str, Any]]]:
    """Resolve a selector and apply one output-resolution tier."""
    return [
        (case_id, build_generator_request(case_id, resolution))
        for case_id in select_generator_case_ids(selector)
    ]

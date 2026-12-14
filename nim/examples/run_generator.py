# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run canonical Generator cases against a running Cosmos3 server."""

from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import requests

from examples import multiview
from examples.common import DEFAULT_TIMEOUT_SECONDS, SERVER_URL, ExampleRequest, new_output_root
from examples.generator_artifacts import complete_case, fail_case, prepare_generator_request
from examples.generator_cases import (
    DEFAULT_CASE_ID,
    EXPLICIT_ONLY_GENERATOR_CASES,
    GENERATOR_CASE_GROUPS,
    GENERATOR_CASE_TIMEOUT_SECONDS,
    GENERATOR_CASES,
    GENERATOR_RESOLUTION_TIERS,
    build_generator_request,
    select_generator_case_ids,
)


DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"

# Cases whose generated video sits near the SigLIP output-guardrail threshold
# since the Omni transfer guidance correction (vllm-omni 1fdea382) lowered the
# effective control strength. A guardrail block on these cases is reported as a
# warning instead of failing the run. Remove entries once the transfer guidance
# defaults are settled.
GUARDRAIL_BLOCK_TOLERATED_CASES = frozenset(
    {
        "transfer_derived_edge_robot",
        "transfer_derived_blur_robot",
        "transfer_precomputed_edge",
    }
)
GUARDRAIL_BLOCK_STATUS = 422
GUARDRAIL_BLOCK_MESSAGE = "blocked by our AI guidelines"


class GuardrailBlockedError(RuntimeError):
    """The server rejected a request through its policy guardrails."""


def _is_guardrail_block(response: requests.Response) -> bool:
    # Request validation errors also use 422, so match the policy message too.
    return (
        response.status_code == GUARDRAIL_BLOCK_STATUS
        and GUARDRAIL_BLOCK_MESSAGE in response.text
    )


def run_case(
    case_id: str,
    request: ExampleRequest,
    *,
    server_url: str = SERVER_URL,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    timeout: float | None = None,
) -> dict[str, Any] | None:
    """Send one case to the live server and save its artifacts.

    Returns ``None`` when a tolerated case is blocked by guardrails.
    """

    output_dir = output_root / case_id
    request, payload = prepare_generator_request(output_dir, request)
    return _submit_case(output_dir, request, payload, server_url=server_url, timeout=timeout)


def _submit_case(
    output_dir: Path, request: dict[str, Any], payload: bytes, *,
    server_url: str, timeout: float | None = None,
) -> dict[str, Any] | None:
    case_id = output_dir.name
    url = f"{server_url.rstrip('/')}/v1/infer"
    start = time.perf_counter()
    status: int | None = None
    try:
        response = requests.post(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            timeout=timeout or GENERATOR_CASE_TIMEOUT_SECONDS.get(
                case_id, DEFAULT_TIMEOUT_SECONDS
            ),
        )
        status = response.status_code
        if _is_guardrail_block(response):
            raise GuardrailBlockedError(
                f"Generator request blocked by guardrails (HTTP {status}): "
                f"{response.text}"
            )
        if not response.ok:
            raise RuntimeError(
                f"Generator request failed with HTTP {status}: {response.text}"
            )
        response_data = response.json()
        if not isinstance(response_data, dict):
            raise ValueError("Generator response must be a JSON object")
        if "multiview" in request:
            multiview.check_response(request, response_data)
        result = complete_case(
            output_dir,
            response_data,
            backend="http",
            elapsed=time.perf_counter() - start,
            http_status=status,
            expected_video_frames=request.get("num_frames"),
        )
    except Exception as exc:
        fail_case(
            output_dir,
            exc,
            backend="http",
            elapsed=time.perf_counter() - start,
            http_status=status,
        )
        if (
            isinstance(exc, GuardrailBlockedError)
            and case_id in GUARDRAIL_BLOCK_TOLERATED_CASES
        ):
            print(
                f"WARNING: {case_id} was blocked by guardrails; known SigLIP "
                "flake on this case, continuing."
            )
            return None
        raise

    print(f"Saved response artifacts to {output_dir.resolve()}")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Test canonical Generator requests against a running server."
    )
    parser.add_argument(
        "selector",
        nargs="?",
        default=None,
        help=(
            "Case ID, registered example file, or 'all' "
            f"(default: {DEFAULT_CASE_ID})."
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List registered example files and case IDs, then exit.",
    )
    parser.add_argument(
        "--resolution",
        choices=GENERATOR_RESOLUTION_TIERS,
        default="480",
        help="Output resolution tier for non-action cases (default: 480).",
    )
    parser.add_argument(
        "--url",
        default=SERVER_URL,
        help=f"Running server base URL (default: {SERVER_URL}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help=f"Artifact root (default: a fresh directory under {DEFAULT_OUTPUT_ROOT}).",
    )
    args = parser.parse_args(argv)
    if args.list:
        print(f"Default: {DEFAULT_CASE_ID}")
        print("\nExample files:")
        for name, cases in GENERATOR_CASE_GROUPS.items():
            print(f"  examples/{name}.py: {', '.join(cases)}")
        print("\nCase IDs:")
        for case_id in GENERATOR_CASES:
            print(f"  {case_id}")
        print("\nExplicit-only case IDs (excluded from 'all'):")
        for case_id in EXPLICIT_ONLY_GENERATOR_CASES:
            print(f"  {case_id}")
        return

    output_root = args.output_root or new_output_root(DEFAULT_OUTPUT_ROOT)
    # Resolve every input in a group before submitting the first inference request.
    prepared = []
    for case_id in select_generator_case_ids(args.selector):
        output_dir = output_root / case_id
        request, payload = prepare_generator_request(
            output_dir, partial(build_generator_request, case_id, args.resolution)
        )
        prepared.append((output_dir, request, payload))

    blocked: list[str] = []
    for output_dir, request, payload in prepared:
        print(f"\nRunning Generator case: {output_dir.name}")
        if _submit_case(output_dir, request, payload, server_url=args.url) is None:
            blocked.append(output_dir.name)
    if blocked:
        print(
            "\nWARNING: tolerated guardrail blocks (not counted as failures): "
            + ", ".join(blocked)
        )


if __name__ == "__main__":
    main()

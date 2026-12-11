# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run canonical Reasoner cases against a running Cosmos3 server."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Sequence

from examples.common import SERVER_URL, ExampleRequestError, new_output_root
from examples.reasoner import OUTPUT_NAMES, REQUESTS, run_video_uuid_cache
from examples.reasoner_client import (
    run_chat_completion_request,
    run_responses_request,
    run_streaming_request,
)
from examples.reasoner_streaming import SESSION_CASES, run_frame_session


DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"
DEFAULT_SELECTOR = "all"
DEFAULT_MODEL = "nvidia/cosmos3-nano-reasoner"
CHAT_CASES = tuple(REQUESTS)
RESPONSES_CASE = "responses_image_caption"
STREAMING_CASE = "streaming_image_caption"
REASONER_CASES = (*CHAT_CASES, RESPONSES_CASE, STREAMING_CASE, *SESSION_CASES)
CACHE_CASES = ("video_uuid_cache", "video_uuid_early_lookup")


def select_reasoner_cases(selector: str | None) -> tuple[str, ...]:
    """Resolve one public case ID or the complete Reasoner smoke suite."""

    selected = selector or DEFAULT_SELECTOR
    if selected == "all":
        return REASONER_CASES
    if selected not in (*REASONER_CASES, *CACHE_CASES):
        choices = ", ".join((*REASONER_CASES, *CACHE_CASES, "all"))
        raise ValueError(f"Unknown Reasoner case {selected!r}; choose one of: {choices}")
    return (selected,)


def _caption_request(case_id: str, model: str) -> dict:
    if case_id == RESPONSES_CASE:
        from examples.reasoner_responses import REQUEST as request
    else:
        request = REQUESTS[case_id]
    return {**request, "model": model}


def run_selected_cases(
    selector: str | None = None,
    *,
    model: str = DEFAULT_MODEL,
    server_url: str = SERVER_URL,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Run selected Reasoner requests, stopping at the first failure."""

    for case_id in select_reasoner_cases(selector):
        print(f"\nRunning Reasoner case: {case_id}")
        if case_id in CACHE_CASES:
            run_video_uuid_cache(
                server_url=server_url,
                outputs_root=output_root,
                verify_early_lookup=case_id == "video_uuid_early_lookup",
            )
        elif case_id in CHAT_CASES:
            run_chat_completion_request(
                partial(_caption_request, case_id, model),
                OUTPUT_NAMES[case_id],
                server_url=server_url,
                outputs_root=output_root,
            )
        elif case_id == RESPONSES_CASE:
            run_responses_request(
                partial(_caption_request, case_id, model),
                "reasoner_responses_image_caption",
                server_url=server_url,
                outputs_root=output_root,
            )
        elif case_id in SESSION_CASES:
            run_frame_session(case_id, server_url=server_url, outputs_root=output_root)
        else:
            from examples.reasoner_stream import REQUEST as STREAMING_REQUEST

            run_streaming_request(
                {**STREAMING_REQUEST, "model": model},
                server_url=server_url,
            )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Test canonical Reasoner requests against a running server."
    )
    parser.add_argument(
        "selector",
        nargs="?",
        default=DEFAULT_SELECTOR,
        choices=(*REASONER_CASES, *CACHE_CASES, "all"),
        help="Reasoner case ID or 'all' (default: all; excludes cache diagnostics).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List Reasoner case IDs, then exit.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Served Reasoner model name (default: {DEFAULT_MODEL}).",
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
        print(f"Default: {DEFAULT_SELECTOR}")
        print("\nCase IDs:")
        for case_id in REASONER_CASES:
            print(f"  {case_id}")
        print("\nOptional cache diagnostics (excluded from 'all'):")
        for case_id in CACHE_CASES:
            print(f"  {case_id}")
        return

    output_root = args.output_root or new_output_root(DEFAULT_OUTPUT_ROOT)
    run_selected_cases(
        args.selector,
        model=args.model,
        server_url=args.url,
        output_root=output_root,
    )


if __name__ == "__main__":
    try:
        main()
    except (ExampleRequestError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

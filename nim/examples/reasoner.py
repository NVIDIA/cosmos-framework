# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run canonical Cosmos3 Reasoner image and video caption requests."""

from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from openai import APIStatusError

from examples.common import (
    ExampleRequestError,
    SERVER_URL,
    media_to_data_url,
    write_json,
)
from examples.reasoner_client import run_chat_completion_request


MODEL = "nvidia/cosmos3-nano-reasoner"
ASSETS = Path(__file__).resolve().parent / "assets"

REQUESTS = {
    "image_caption": {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": media_to_data_url(ASSETS / "robot_153.jpg")
                        },
                    },
                    {"type": "text", "text": "Caption the image in detail."},
                ],
            }
        ],
        "max_tokens": 4096,
        "seed": 0,
    },
    "video_caption": {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": media_to_data_url(ASSETS / "video_caption.mp4")
                        },
                    },
                    {"type": "text", "text": "Describe the video in detail."},
                ],
            }
        ],
        "max_tokens": 4096,
        "media_io_kwargs": {"video": {"fps": 4.0}},
    },
}

OUTPUT_NAMES = {case: f"reasoner_{case}" for case in REQUESTS}


def run_video_uuid_cache(
    *,
    server_url: str = SERVER_URL,
    outputs_root: Path | None = None,
    verify_early_lookup: bool = False,
) -> None:
    """Prove video reuse with a UUID-only request and an uncached control.

    The optional early-lookup probe sends invalid bytes under a warm UUID;
    it requires early UUID lookup (on by default for Reasoner). Neither check
    relies on timing or identical generated text across requests.
    """
    if outputs_root is None:
        outputs_root = Path(__file__).resolve().parent / "outputs"
    output_name = (
        "reasoner_video_uuid_early_lookup"
        if verify_early_lookup else "reasoner_video_uuid_cache"
    )
    output_dir = outputs_root / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "result.json"
    summary_path.unlink(missing_ok=True)
    request = deepcopy(REQUESTS["video_caption"])
    request.update(max_tokens=64, temperature=0, seed=0)
    media = request["messages"][0]["content"][0]
    media["uuid"] = uuid4().hex
    video_url = media["video_url"]["url"]
    results = {}

    def send(stage: str):
        return run_chat_completion_request(
            request, stage, server_url=server_url, outputs_root=output_dir
        )

    def expect_rejection(stage: str, message: str) -> None:
        try:
            send(stage)
        except ExampleRequestError as exc:
            cause = exc.__cause__
            if not (
                isinstance(cause, APIStatusError)
                and cause.status_code == 400
                and message in str(cause)
            ):
                raise
            results[stage] = {"expected_http_status": 400}
            print(f"Confirmed {stage}: HTTP 400 ({message})")
        else:
            raise ExampleRequestError(f"{stage}: expected HTTP 400 ({message})")

    # A fresh UUID must fail without media, then succeed once populated.
    media["video_url"]["url"] = None
    expect_rejection("cold_uuid", "Cache miss for video")
    media["video_url"]["url"] = video_url
    results["warm"] = send("warm")
    media["video_url"]["url"] = None
    results["uuid_only"] = send("uuid_only")
    print("Confirmed video cache reuse: UUID-only request succeeded without video bytes.")

    if verify_early_lookup:
        # Valid base64 containing 'not a video': any attempt to decode must fail.
        media["video_url"]["url"] = "data:video/mp4;base64,bm90IGEgdmlkZW8="
        request["skip_early_mm_lookup"] = True
        expect_rejection("decode_control", "Unsupported or malformed video")
        request["skip_early_mm_lookup"] = False
        results["early_lookup"] = send("early_lookup")
        print("Confirmed early UUID lookup: invalid video bytes were not decoded.")

    write_json(summary_path, {"uuid": media["uuid"], "checks": results})
    print(
        "These checks prove multimodal processor-cache reuse. KV-prefix reuse is "
        "separate; inspect usage.prompt_tokens_details.cached_tokens (if exposed) "
        "or vllm:prefix_cache_hits_total at /v1/metrics."
    )


def main() -> None:
    for case, request in REQUESTS.items():
        print(f"\nRunning reasoner case: {case}")
        run_chat_completion_request(request, OUTPUT_NAMES[case])


if __name__ == "__main__":
    try:
        main()
    except ExampleRequestError as exc:
        raise SystemExit(str(exc)) from exc

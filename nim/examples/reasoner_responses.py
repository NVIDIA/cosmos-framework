# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run a Cosmos3 Reasoner image-caption request through the Responses API."""

from pathlib import Path

from examples.common import (
    ExampleRequestError,
    media_to_data_url,
)
from examples.reasoner_client import run_responses_request


MODEL = "nvidia/cosmos3-nano-reasoner"
ASSETS = Path(__file__).resolve().parent / "assets"

REQUEST = {
    "model": MODEL,
    "input": [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "detail": "auto",
                    "image_url": media_to_data_url(ASSETS / "robot_153.jpg"),
                },
                {"type": "input_text", "text": "Caption the image in detail."},
            ],
        }
    ],
    "max_output_tokens": 4096,
    "store": False,
}


def main() -> None:
    run_responses_request(REQUEST, "reasoner_responses_image_caption")


if __name__ == "__main__":
    try:
        main()
    except ExampleRequestError as exc:
        raise SystemExit(str(exc)) from exc

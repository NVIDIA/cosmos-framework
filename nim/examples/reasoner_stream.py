# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Stream one Cosmos3 Reasoner image-caption response to the terminal."""

from pathlib import Path

from examples.common import (
    ExampleRequestError,
    media_to_data_url,
)
from examples.reasoner_client import run_streaming_request


MODEL = "nvidia/cosmos3-nano-reasoner"
ASSETS = Path(__file__).resolve().parent / "assets"

REQUEST = {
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
    "stream": True,
}


def main() -> None:
    run_streaming_request(REQUEST)


if __name__ == "__main__":
    try:
        main()
    except ExampleRequestError as exc:
        raise SystemExit(str(exc)) from exc

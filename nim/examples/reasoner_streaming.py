# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Smoke cases for successive frames in a Reasoner REST streaming session."""

import base64
import json
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import requests

from examples.common import ExampleRequestError
from examples.streaming_rest import PREFIX, request_json

ASSETS = Path(__file__).resolve().parent / "assets"
FRAME_INPUTS = (
    ("robot_153.jpg", "Describe the robots in one sentence."),
    ("car_driving.jpg", "Describe the road ahead in one sentence."),
)
SESSION_CASES = ("streaming_frames", "streaming_frames_with_text")


def _encode_frame(path: Path) -> str:
    """Keep the original JPEG when it fits the streaming API's 4 MP limit."""
    from PIL import Image

    data = path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > 2048**2:
            image.thumbnail((2048, 2048))
            resized = BytesIO()
            image.convert("RGB").save(resized, format="JPEG", quality=85)
            data = resized.getvalue()
    return base64.b64encode(data).decode("ascii")


def run_frame_session(case_id: str, *, server_url: str, outputs_root: Path) -> None:
    """Require ordered, nonempty replies and release the session on failure."""
    output_dir = outputs_root / f"reasoner_{case_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    result_path.unlink(missing_ok=True)
    config = {
        "system_prompt": (
            "Describe each incoming image briefly. "
            "Follow any instructions accompanying it."
        ),
        "question": "What is visible?",
        "sampling": {"max_tokens": 128, "temperature": 0},
    }
    root = server_url.rstrip("/") + PREFIX
    replies = []
    try:
        with requests.Session() as http:
            created = request_json(http, "POST", root, 201, json=config)
            sid = created["session_id"]
            session_url = f"{root}/{quote(sid, safe='')}"
            try:
                for index, (filename, text) in enumerate(FRAME_INPUTS):
                    body = {"image_b64": _encode_frame(ASSETS / filename)}
                    if case_id == "streaming_frames_with_text":
                        body["text"] = text
                    reply = request_json(
                        http, "POST", session_url + "/frame", 200, json=body
                    )
                    if reply["frame_index"] != index:
                        raise ExampleRequestError(
                            f"Expected frame {index}, got {reply['frame_index']}"
                        )
                    if not isinstance(reply.get("text"), str) or not reply["text"].strip():
                        raise ExampleRequestError(f"Frame {index} returned no text")
                    replies.append(reply)
                    print(f"Frame {index}: {reply['text']}", flush=True)
            finally:
                closed = request_json(http, "DELETE", session_url, 200)
            if closed["session_id"] != sid or closed["frames"] != len(replies):
                raise ExampleRequestError(f"Unexpected close response: {closed}")
    except (requests.RequestException, RuntimeError, KeyError, ValueError, OSError) as exc:
        raise ExampleRequestError(f"{case_id} failed: {exc}") from exc
    result_path.write_text(json.dumps({
        "session": created, "frames": replies, "closed": closed,
    }, indent=2) + "\n")

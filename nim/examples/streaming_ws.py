# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Drive the Cosmos3 Reasoner streaming-video API over its WebSocket.

Opens one session, pushes a video's frames one at a time, and prints the
model's per-frame report. The session lives exactly as long as the socket, so
closing the connection releases its engine-side KV and encoder state.

Requires the server to be started with ``COSMOS3_STREAMING__ENABLED=true``.

    uv run --locked python -m examples.streaming_ws
    uv run --locked python -m examples.streaming_ws --video path/to/clip.mp4 --fps 2
    uv run --locked python -m examples.streaming_ws --frame-format base64

The ``websockets`` package is required client-side:

    uv run --with websockets python -m examples.streaming_ws
"""

import argparse
import asyncio
import base64
import io
import json
import sys
from pathlib import Path

from examples.common import SERVER_URL


ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_VIDEO = ASSETS / "video_caption.mp4"

SYSTEM_PROMPT = (
    "You are monitoring a live video feed. For each frame, report in one short "
    "sentence what is happening and flag anything hazardous."
)


def _ws_url(server_url: str) -> str:
    """Turn the server's HTTP base URL into the streaming WebSocket URL."""
    scheme, _, rest = server_url.rstrip("/").partition("://")
    ws_scheme = "wss" if scheme == "https" else "ws"
    return f"{ws_scheme}://{rest}/v1/streaming/ws"


def iter_frames(video: Path, fps: float, max_frames: int, loop: bool = False):
    """Yield JPEG-encoded frames sampled from ``video`` at ``fps``.

    With ``loop``, the clip repeats until ``max_frames`` is reached, so a short
    sample can drive a session far longer than its own length -- which is how
    you exercise sustained retention/eviction rather than a single window.
    """
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on the host env
        raise SystemExit(
            "PyAV is required to decode the sample video: pip install av"
        ) from exc

    emitted = 0
    while True:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            source_fps = float(stream.average_rate or 30.0)
            step = max(1, round(source_fps / fps))
            for index, frame in enumerate(container.decode(stream)):
                if index % step:
                    continue
                buf = io.BytesIO()
                frame.to_image().save(buf, format="JPEG", quality=85)
                yield buf.getvalue()
                emitted += 1
                if emitted >= max_frames:
                    return
        if not loop:
            return


async def run(args: argparse.Namespace) -> int:
    try:
        import websockets
    except ImportError as exc:
        raise SystemExit(
            "The websockets package is required: uv run --with websockets ..."
        ) from exc

    url = _ws_url(args.url)
    print(f"connecting to {url}")

    # max_size bounds inbound frames only; our outbound frames can be large.
    async with websockets.connect(url, max_size=None, open_timeout=30) as ws:
        await ws.send(
            json.dumps(
                {
                    "op": "create",
                    "system_prompt": SYSTEM_PROMPT,
                    "question": args.question,
                    "fps": args.fps,
                    "frame_format": args.frame_format,
                    "sampling": {"max_tokens": args.max_tokens},
                    "retention": {"max_video_segments": args.max_video_segments},
                }
            )
        )
        created = json.loads(await ws.recv())
        if created.get("op") != "created":
            print(f"session create failed: {created}", file=sys.stderr)
            return 1
        print(f"session {created['session_id']} on {created['model']}\n")

        frames = 0
        for index, payload in enumerate(iter_frames(args.video, args.fps, args.max_frames, args.loop)):
            if args.frame_format == "binary":
                await ws.send(payload)
            else:
                await ws.send(
                    json.dumps(
                        {
                            "op": "frame",
                            "image_b64": base64.b64encode(payload).decode(),
                            "text": args.frame_text[index] if index < len(args.frame_text) else "",
                        }
                    )
                )

            reply = json.loads(await ws.recv())
            if reply.get("op") == "error":
                print(f"[error {reply['code']}] {reply['message']}", file=sys.stderr)
                if reply.get("fatal"):
                    return 1
                continue

            frames += 1
            latency = reply.get("latency_s")
            suffix = f"  ({latency:.2f}s)" if latency is not None else ""
            if not args.quiet or reply["frame_index"] % 10 == 0:
                print(f"frame {reply['frame_index']:>4}: {reply['text']}{suffix}")

        await ws.send(json.dumps({"op": "delete"}))
        closed = json.loads(await ws.recv())
        print(f"\nclosed after {closed.get('frames', frames)} frames")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=SERVER_URL)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Repeat the clip until --max-frames, to drive long sessions.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print only every 10th caption (for long runs).",
    )
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--max-video-segments", type=int, default=16)
    parser.add_argument(
        "--frame-format", choices=("binary", "base64"), default="binary"
    )
    parser.add_argument(
        "--question",
        default="What is happening in this feed?",
        help="Sent with the first frame only.",
    )
    parser.add_argument("--frame-text", action="append", default=[],
                        help="Text for successive frames; repeat once per frame")
    args = parser.parse_args()

    if args.frame_text and args.frame_format == "binary":
        parser.error("--frame-text requires --frame-format base64")
    if not args.video.is_file():
        parser.error(f"video not found: {args.video}")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())

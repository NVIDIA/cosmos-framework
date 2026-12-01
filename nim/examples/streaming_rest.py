# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Create worker-owned video sessions, upload frames over HTTP, then delete.

Run from cosmos3/: uv run --locked python -m examples.streaming_rest
The default URL is the shared Dynamo frontend. No WebSocket connection is used.
"""

import argparse
import base64
import math
import sys
import time
from urllib.parse import quote

import requests

# Reuse the existing video sampler; its WebSocket dependency is imported only
# inside that example's run(), which this HTTP example never calls.
from examples.streaming_ws import DEFAULT_VIDEO, SYSTEM_PROMPT, iter_frames

PREFIX = "/v1/streaming/sessions"


def request_json(http, method, url, expected_status, **kwargs):
    # requests.Session has no automatic retries by default. Replaying a create
    # or frame after a lost response could mutate the session twice.
    response = http.request(method, url, timeout=(10, 180), **kwargs)
    if response.status_code != expected_status:
        raise RuntimeError(
            f"{method} {url}: HTTP {response.status_code}: {response.text[:1200]}"
        )
    return response.json()


def stream_sessions(
    http, frames, *, url, followup_url, config, sessions=1, frame_format="binary",
    frame_text=(),
):
    """Interleave uploads to independent sessions, keeping one frame in flight."""
    if frame_text and frame_format == "binary":
        raise ValueError("--frame-text requires --frame-format base64")
    create_url = url.rstrip("/") + PREFIX
    session_root = followup_url.rstrip("/") + PREFIX
    active = {}  # opaque session ID -> number of acknowledged frames
    cleanup_errors = []
    try:
        for _ in range(sessions):
            created = request_json(http, "POST", create_url, 201, json=config)
            sid = created["session_id"]
            active[sid] = 0
            print(f"Created session {sid} via {url}", flush=True)

        for index, frame in enumerate(frames):
            text = frame_text[index] if index < len(frame_text) else ""
            body = (
                {"data": frame, "headers": {"Content-Type": "image/jpeg"}}
                if frame_format == "binary"
                else {"json": {"image_b64": base64.b64encode(frame).decode("ascii"), "text": text}}
            )
            for sid in active:
                started = time.monotonic()
                reply = request_json(
                    http,
                    "POST",
                    f"{session_root}/{quote(sid, safe='')}/frame",
                    200,
                    **body,
                )
                active[sid] += 1
                if reply["frame_index"] != index:
                    raise RuntimeError(
                        f"Session {sid}: expected frame {index}, got {reply['frame_index']}"
                    )
                elapsed = time.monotonic() - started
                print(
                    f"[{sid}] frame {index:04d} ({elapsed:.2f}s HTTP): {reply['text']}",
                    flush=True,
                )
        if not any(active.values()):
            raise RuntimeError("The input video produced no frames")
    finally:
        # REST has no disconnect teardown: explicitly release all sessions,
        # including earlier ones when a later create/upload fails.
        for sid, count in active.items():
            try:
                closed = request_json(
                    http,
                    "DELETE",
                    f"{session_root}/{quote(sid, safe='')}",
                    200,
                )
                if closed["session_id"] != sid or closed["frames"] != count:
                    raise RuntimeError(f"Unexpected close response for {sid}: {closed}")
                print(
                    f"Deleted session {sid}: {count} frames via {followup_url}",
                    flush=True,
                )
            except (
                requests.RequestException,
                RuntimeError,
                KeyError,
                ValueError,
            ) as exc:
                cleanup_errors.append(str(exc))
                print(f"Session cleanup failed: {exc}", file=sys.stderr)
    if cleanup_errors:
        raise RuntimeError(
            "One or more sessions could not be deleted; see errors above"
        )


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="http://localhost:18000", help="URL used to create sessions"
    )
    parser.add_argument(
        "--followup-url", help="URL used for frames and deletion (default: --url)"
    )
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Video sampling rate; uploads run as fast as replies arrive",
    )
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument(
        "--loop", action="store_true", help="Repeat the video until --max-frames"
    )
    parser.add_argument(
        "--sessions",
        type=int,
        default=1,
        help="Independent sessions receiving the same frames",
    )
    parser.add_argument(
        "--frame-format", choices=["binary", "base64"], default="binary"
    )
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    parser.add_argument("--question", default="What is happening in this feed?")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument(
        "--model", help="Optional served model name; omitted by default"
    )
    parser.add_argument("--frame-text", action="append", default=[],
                        help="Text for successive frames; repeat once per frame")
    args = parser.parse_args()
    if args.frame_text and args.frame_format == "binary":
        parser.error("--frame-text requires --frame-format base64")
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    if min(args.max_frames, args.max_tokens, args.sessions) < 1:
        parser.error("--max-frames, --max-tokens and --sessions must be positive")
    config = {
        "system_prompt": args.system_prompt,
        "question": args.question,
        "fps": args.fps,
        "sampling": {"max_tokens": args.max_tokens},
    }
    if args.model:
        config["model"] = args.model
    # Keep the worker's retention defaults; they match its encoder-cache budget.
    frames = iter_frames(args.video, args.fps, args.max_frames, loop=args.loop)
    try:
        with requests.Session() as http:
            stream_sessions(
                http,
                frames,
                url=args.url,
                followup_url=args.followup_url or args.url,
                config=config,
                sessions=args.sessions,
                frame_format=args.frame_format,
                frame_text=args.frame_text,
            )
    except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
        print(f"Streaming failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted; session deletion was attempted.", file=sys.stderr)
        return 130
    finally:
        frames.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

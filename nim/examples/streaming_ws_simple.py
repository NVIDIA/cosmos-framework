#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Minimal streaming-video WebSocket client. Standalone -- copy it anywhere.

Unlike ``streaming_ws.py`` this imports nothing from the repo and needs no
video decoder: it sends image files you already have. The only dependency is
``websockets``.

Run it against a server started with COSMOS3_STREAMING__ENABLED=true:

    pip install websockets
    python3 streaming_ws_simple.py frame1.jpg frame2.jpg frame3.jpg
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path


async def run(args) -> int:
    import websockets

    frames = [Path(p) for p in args.images]
    missing = [p for p in frames if not p.is_file()]
    if missing:
        print(f"no such image(s): {missing}", file=sys.stderr)
        return 2
    if args.repeat > 1:
        frames = frames * args.repeat

    async with websockets.connect(args.url, max_size=None, open_timeout=30) as ws:
        # 1. create -- the session lives exactly as long as this connection
        create = {
            "op": "create",
            "system_prompt": args.system_prompt,
            "question": args.question,
            "fps": args.fps,
            "sampling": {"max_tokens": args.max_tokens},
        }
        if args.max_video_segments:
            create["retention"] = {"max_video_segments": args.max_video_segments}
        await ws.send(json.dumps(create))

        reply = json.loads(await ws.recv())
        if reply.get("op") != "created":
            print(f"create failed: {reply}", file=sys.stderr)
            return 1
        print(f"session {reply['session_id']}\n")

        # 2. one frame at a time; await each reply before sending the next
        for path in frames:
            await ws.send(path.read_bytes())          # binary = a frame
            reply = json.loads(await ws.recv())
            if reply.get("op") == "error":
                print(f"[error {reply['code']}] {reply['message']}", file=sys.stderr)
                if reply.get("fatal"):
                    return 1
                continue
            latency = reply.get("latency_s")
            suffix = f"  ({latency:.2f}s)" if latency is not None else ""
            print(f"frame {reply['frame_index']:>4}: {reply['text']}{suffix}")

        # 3. delete (closing the socket would do the same)
        await ws.send(json.dumps({"op": "delete"}))
        closed = json.loads(await ws.recv())
        print(f"\nclosed after {closed.get('frames')} frames")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+", help="image files to send as frames")
    p.add_argument("--url", default="ws://localhost:18000/v1/streaming/ws")
    p.add_argument(
        "--system-prompt",
        default=(
            "You are monitoring a live video feed. For each frame, report in "
            "one short sentence what is happening and flag anything hazardous."
        ),
    )
    p.add_argument("--question", default="What is happening in this feed?")
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument(
        "--max-video-segments",
        type=int,
        default=0,
        help="override the server's default retention window (0 = server default)",
    )
    p.add_argument(
        "--repeat", type=int, default=1, help="send the image list N times over"
    )
    args = p.parse_args()
    try:
        return asyncio.run(run(args))
    except ModuleNotFoundError:
        print("this client needs: pip install websockets", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

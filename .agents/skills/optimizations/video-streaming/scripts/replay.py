#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["av==19.0.2", "pillow==13.0.0", "requests==2.34.2"]
# ///
"""Drive the checkout's OSS REST client and save one session for inspection."""

import argparse
import hashlib
import io
import json
import math
import sys
import time
import warnings
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import requests
from benchmark import TASK_CONFIGS, replay_task

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ROOT = "/v1/streaming/sessions"


# The endpoint's default window differs from the dataclass default for partial overrides.
RETENTION = dict(
    max_video_segments=30,
    max_text_tokens=None,
    max_session_tokens=7000,
    reprefill_threshold=0.7,
    eviction_policy="sliding_window",
)
SERVER_RETENTION = {**RETENTION, "max_video_segments": 8}


def sample_manifest(video, fps, count, loop):
    """Recover timestamps the OSS byte generator drops, before opening a session."""
    import av

    samples = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        source_fps = float(stream.average_rate or 30.0)
        stride = max(1, round(source_fps / fps))
        for index, frame in enumerate(container.decode(stream)):
            if index % stride:
                continue
            # Check the second pass against the actual bytes sent by the OSS sampler.
            buf = io.BytesIO()
            frame.to_image().save(buf, format="JPEG", quality=85)
            samples.append(
                {
                    "source_index": index,
                    "source_pts": frame.pts,
                    "source_time_s": frame.time,
                    "jpeg_sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
                }
            )
            if len(samples) == count:
                break
        time_base = str(stream.time_base)
    if not samples or (not loop and len(samples) < count):
        raise ValueError(f"Requested {count} samples but found {len(samples)}. Check duration and actual stride.")
    selected = [dict(samples[i % len(samples)], loop_index=i // len(samples)) for i in range(count)]
    times = [s["source_time_s"] for s in samples]
    rate = None
    if len(times) > 1 and None not in times and all(b > a for a, b in zip(times, times[1:])):
        rate = (len(times) - 1) / (times[-1] - times[0])
    if rate is None:
        warnings.warn("Effective FPS is unknown. Need at least two distinct increasing timestamps per pass.")
    elif not math.isclose(rate, fps, rel_tol=1e-6):
        warnings.warn(f"Requested {fps:g} FPS but measured {rate:g} FPS from source timestamps (stride {stride})")
    return selected, {
        "requested_fps": fps,
        "effective_fps": rate,
        "sampler_source_fps": source_fps,
        "stride": stride,
        "time_base": time_base,
        "loop": loop,
    }


class Fixture:
    """Simulate only transport acknowledgements, without a network or model."""

    def __init__(self):
        self.frames = 0
        self.path = None

    def request(self, method, url, **kwargs):
        path = urlsplit(url).path
        sid = "fixture.session"
        status = 200
        if method == "POST" and path == ROOT and self.path is None:
            self.path = ROOT + "/" + sid
            config = kwargs["json"]
            status = 201
            override = config.get("retention")
            data = {
                "session_id": sid,
                "model": config.get("model") or "fixture",
                "fps": config.get("fps", 1.0),
                "retention": SERVER_RETENTION if override is None else {**RETENTION, **override},
            }
        elif method == "POST" and self.path and path == self.path + "/frame":
            if kwargs["headers"]["Content-Type"] != "image/jpeg" or not kwargs["data"].startswith(b"\xff\xd8"):
                raise ValueError("Expected an encoded JPEG")
            data = {"frame_index": self.frames, "text": f"Fixture acknowledgement {self.frames}"}
            self.frames += 1
        elif method == "DELETE" and path == self.path:
            data = {"session_id": sid, "frames": self.frames, "closed": True}
            self.path = None
        else:
            raise ValueError(f"Unexpected fixture request {method} {path}")
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(data).encode()
        return response


class Trace:
    """Observe the client's requests without changing its retry or cleanup policy."""

    def __init__(self, transport, samples=None):
        self.samples = iter(samples) if samples is not None else None
        self.transport = transport
        self.events = []

    def request(self, method, url, **kwargs):
        event = {"method": method, "status": None}
        if "data" in kwargs:
            digest = hashlib.sha256(kwargs["data"]).hexdigest()
            if self.samples is not None:
                event.update(next(self.samples))
                if event["jpeg_sha256"] != digest:
                    raise ValueError("OSS sample differs from its timestamp manifest. Refusing to mislabel the frame.")
            event["jpeg_sha256"] = digest
        self.events.append(event)
        event["start_unix_ns"] = time.time_ns()
        start = time.monotonic()
        try:
            response = self.transport.request(method, url, **kwargs)
        finally:
            elapsed = time.monotonic() - start
            event["end_unix_ns"] = time.time_ns()
            if "data" in kwargs and not isinstance(self.transport, Fixture):
                event["client_ms"] = round(1000 * elapsed, 3)
        event["status"] = response.status_code
        if response.ok:
            event["reply"] = response.json()
        return response


def verify(events, count, config, defaults=None):
    if len(events) != count + 2:
        raise ValueError(f"Expected {count} frames between create and delete. Check clip duration and FPS.")
    created, *frames, deleted = events
    if created["status"] != 201 or deleted["method"] != "DELETE" or deleted["status"] != 200:
        raise ValueError("Missing successful create or delete")
    session = created["reply"]
    if not session["session_id"] or not session["model"] or session["fps"] != config.get("fps", 1.0):
        raise ValueError("Invalid session metadata")
    if config.get("model") is not None and config["model"] != session["model"]:
        raise ValueError("Unexpected served model")
    retention = config.get("retention")
    if retention is None:
        retention = (defaults or {}).get("retention", {})
    for key, value in retention.items():
        if session["retention"][key] != value:
            raise ValueError(f"Unexpected retention value for {key}")
    for i, event in enumerate(frames):
        reply = event["reply"]
        if event["status"] != 200 or reply["frame_index"] != i or not event.get("jpeg_sha256"):
            raise ValueError(f"Invalid acknowledgement at frame {i}")
        if not isinstance(reply.get("text"), str) or not reply["text"].strip():
            raise ValueError(f"Empty reply at frame {i}")
    close = deleted["reply"]
    if close["session_id"] != session["session_id"] or close["frames"] != count or close["closed"] is not True:
        raise ValueError("Close acknowledgement does not match the session")


def check_model(config, defaults):
    if config.get("model") is not None and config["model"] != defaults["model"]:
        raise ValueError(
            "The requested model differs from GET /v1/streaming/config. "
            "Omit model or copy that endpoint's exact model value, which can be a checkpoint path."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--fixture", action="store_true", help="Use local synthetic acknowledgements")
    target.add_argument("--url", help="Existing Reasoner base URL without /v1")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Cosmos Framework root")
    parser.add_argument("--video", type=Path, default=ASSETS / "video_caption.mp4")
    parser.add_argument("--config", type=Path, default=ASSETS / "session.json")
    parser.add_argument(
        "--task", choices=tuple(TASK_CONFIGS), help="Record which observation to score for a custom prompt"
    )
    parser.add_argument("--window", type=int, help="Override max_video_segments in the create body")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--loop", action="store_true", help="Repeat clip for stress testing only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    nim = repo / "nim"
    if not (nim / "examples/streaming_rest.py").is_file():
        parser.error("Set --repo to the Cosmos Framework root with the OSS client")
    sys.path.insert(0, str(nim))
    from examples.streaming_rest import iter_frames, stream_sessions

    config = json.loads(args.config.read_text())
    try:
        task = replay_task(config, args.task)
    except ValueError as exc:
        parser.error(str(exc))
    fps = config.get("fps", 1.0)
    if args.frames < 1 or not math.isfinite(fps) or fps <= 0:
        parser.error("Frame count and FPS must be positive")
    if args.window is not None:
        if args.window < 1:
            parser.error("--window must be positive")
        config["retention"] = {**(config.get("retention") or {}), "max_video_segments": args.window}
    if config.get("retention") is not None and "max_video_segments" not in config["retention"]:
        warnings.warn("Partial retention uses the engine's 30-segment default. Check admission and the create echo.")
    url = args.url.rstrip("/") if args.url else "https://fixture.invalid"
    if not args.fixture and (not args.url or urlsplit(url).scheme not in ("http", "https")):
        parser.error("Provide an HTTP(S) base URL")
    samples, sampling = sample_manifest(args.video, fps, args.frames, args.loop)
    with args.video.open("rb") as video:
        sampling["video_sha256"] = hashlib.file_digest(video, "sha256").hexdigest()
    frames = iter_frames(args.video, fps, args.frames, loop=args.loop)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with closing(frames), requests.Session() as http, args.out.open("x") as output:
        trace = Trace(Fixture() if args.fixture else http, samples)
        record = {
            "mode": "fixture" if args.fixture else "live",
            "task": task,
            "sampling": sampling,
            "request": config,
            "events": trace.events,
            "ok": False,
        }
        try:
            if args.fixture:
                record["defaults"] = {"retention": SERVER_RETENTION}
            else:
                for route in ("/health", "/v1/streaming/config"):
                    response = http.get(url + route, timeout=(5, 15))
                    if response.status_code != 200:
                        raise RuntimeError(f"{route} returned HTTP {response.status_code}")
                record["defaults"] = response.json()
                check_model(config, record["defaults"])
            stream_sessions(trace, frames, url=url, followup_url=url, config=config)
            verify(trace.events, args.frames, config, record["defaults"])
            record["ok"] = True
        finally:
            json.dump(record, output, indent=2, allow_nan=False)
            output.write("\n")
    print(f"{record['mode']} OK: {args.frames} ordered frames, matching close. Saved {args.out}")


if __name__ == "__main__":
    main()

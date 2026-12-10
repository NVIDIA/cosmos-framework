#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Check one video of this recipe (a control video or a generated clip) against the facts the recipe states.

Skill note (not in the source): added with the public skill. The recipe states that a control video and a
generated clip are 544 wide by 736 high, 121 frames, 30 fps; this script decodes the file with OpenCV and
compares. It needs NumPy and OpenCV only (no ffmpeg, no GPU).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

CONTROL_KEYS = ("edge", "blur", "depth", "seg")


def probe(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = 0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            frames += 1
    finally:
        capture.release()
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "width": width,
        "height": height,
        "frames": frames,
        "fps": round(fps, 3),
    }


def check_spec(path: Path, frames: int) -> tuple[dict, list[str]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    expected = {"model_mode": "video2video", "num_frames": frames, "num_steps": 4, "guidance": 1.0}
    for key, value in expected.items():
        if spec.get(key) != value:
            problems.append(f"spec {key} is {spec.get(key)!r}, expected {value!r}")
    controls = [key for key in CONTROL_KEYS if key in spec]
    control_path = None
    if len(controls) != 1:
        problems.append(f"spec has controls {controls}, expected exactly one")
    else:
        control_path = (path.parent / spec[controls[0]]["control_path"]).resolve()
        if not control_path.is_file():
            problems.append(f"spec control_path does not exist: {control_path}")
    facts = {
        "path": str(path),
        "name": spec.get("name"),
        "control": controls[0] if len(controls) == 1 else None,
        "control_path": str(control_path) if control_path else None,
        **{key: spec.get(key) for key in expected},
    }
    return facts, problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--width", type=int, default=544)
    parser.add_argument("--height", type=int, default=736)
    parser.add_argument("--frames", type=int, default=121)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--spec", type=Path, help="Inference spec JSON to check together with the video.")
    parser.add_argument("--sample-outputs", type=Path, help="sample_outputs.json of the inference run.")
    parser.add_argument("--report", type=Path, help="Write the measured facts to this JSON file.")
    args = parser.parse_args()

    report: dict = {"ok": False, "video": probe(args.video)}
    problems = []
    video = report["video"]
    for key in ("width", "height", "frames"):
        if video[key] != getattr(args, key):
            problems.append(f"video {key} is {video[key]}, expected {getattr(args, key)}")
    if abs(video["fps"] - args.fps) > 0.01:
        problems.append(f"video fps is {video['fps']}, expected {args.fps}")
    if args.spec is not None:
        report["spec"], spec_problems = check_spec(args.spec, args.frames)
        problems += spec_problems
    if args.sample_outputs is not None:
        status = json.loads(args.sample_outputs.read_text(encoding="utf-8")).get("status")
        report["sample_status"] = status
        if status != "success":
            problems.append(f"sample_outputs.json status is {status!r}, expected 'success'")
    report["problems"] = problems
    report["ok"] = not problems

    text = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()

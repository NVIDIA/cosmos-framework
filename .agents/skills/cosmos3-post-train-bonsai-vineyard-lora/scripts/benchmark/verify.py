# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check the partner's fixed evaluation matrix and the native videos before scoring."""

import argparse
import json
import math
from pathlib import Path

import cv2


CLIPS = {
    "panel": ("vineyard_test_000", "vineyard_test_002", "vineyard_test_005",
              "vineyard_test_009", "vineyard_test_021", "vineyard_test_027"),
    "stretch": ("orchard_stretch_000", "orchard_stretch_001", "strawberry_stretch_000", "strawberry_stretch_001"),
}
MODES = {"panel": ("i2v", "seg", "depth", "segdepth"), "stretch": ("i2v", "segdepth")}


def check_video(path, frames):
    reader = cv2.VideoCapture(str(path))
    try:
        width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or (width, height) != (1280, 720) or not math.isclose(fps, 15, abs_tol=0.01):
            raise ValueError(f"{path}: expected readable 1280x720 video at 15 fps")
        decoded = 0
        while reader.grab():
            decoded += 1
        if decoded != frames:
            raise ValueError(f"{path}: expected {frames} frames, decoded {decoded}")
    finally:
        reader.release()


def verify(directory, cohort, videos=False):
    expected = {f"{clip}__{mode}" for clip in CLIPS[cohort] for mode in MODES[cohort]}
    files = {p.stem: p for p in (directory / "specs").glob("*.json")}
    if expected != files.keys():
        raise ValueError(f"{cohort}: missing {sorted(expected-files.keys())}, unexpected {sorted(files.keys()-expected)}")
    for name, path in sorted(files.items()):
        request = json.loads(path.read_text())
        mode = name.split("__")[1]
        frames = 149 if mode == "i2v" else 61
        if (request["name"], request["num_frames"], request["fps"], request["seed"]) != (name, frames, 15, 2026):
            raise ValueError(f"{path}: unexpected name, frame count, fps or seed")
        if mode == "i2v":
            inputs = [request["vision_path"]]
        else:
            controls = ("seg", "depth") if mode == "segdepth" else (mode,)
            inputs = [request[control]["control_path"] for control in controls]
        for source in inputs:
            if not Path(source).is_file():
                raise ValueError(f"{path}: missing input {source}")
        if videos:
            for model in ("base", "lora"):
                check_video(directory / model / name / "vision.mp4", frames)
    print(f"{cohort}: verified {len(expected) * 2} videos" if videos else f"{cohort}: verified {len(expected)} requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=CLIPS)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    verify(args.directory, args.cohort, args.videos)

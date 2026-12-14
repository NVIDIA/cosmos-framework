#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Prepare native inference requests for one Bonsai vineyard clip.

Request fields follow make_specs.py in NVIDIA/cosmos-framework PR #424
(Sandeep Sam Zachariah, Bonsai Robotics, and Paula Ramos, NVIDIA).
"""

import argparse
import base64
import csv
import json
import re
from pathlib import Path

MODES = ("i2v", "seg", "depth", "segdepth")
CONTROLS = {"i2v": (), "seg": ("seg",), "depth": ("depth",), "segdepth": ("seg", "depth")}


def make_request(clip, caption, mode, seed, controls_dir):
    request = {
        "name": f"{clip}__{mode}",
        "prompt": caption,
        "seed": 2026,
        "resolution": "720",
        "aspect_ratio": "16,9",
        "fps": 15,
        "num_steps": 35,
        "shift": 10.0,
    }
    if mode == "i2v":
        return request | {"model_mode": "image2video", "vision_path": str(seed), "num_frames": 149, "guidance": 6.0}
    request.update(
        model_mode="video2video",
        num_frames=61,
        num_video_frames_per_chunk=61,
        num_conditional_frames=1,
        num_first_chunk_conditional_frames=0,
        share_vision_temporal_positions=True,
        guidance=3.0,
        control_guidance=0.9,
        negative_metadata_mode="none",
        negative_prompt_keep_metadata=False,
        emphasize_control_in_prompt=False,
        max_frames=61,
    )
    for control in CONTROLS[mode]:
        request[control] = {"control_path": str(controls_dir / f"{control}.mp4"), "weight": 1.0}
    return request


def check_clip_name(clip):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", clip):
        raise ValueError(f"Invalid clip identifier: {clip!r}")


def read_dataset_clip(data, clip, modes, output):
    check_clip_name(clip)
    with (data / "metadata.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["id"] == clip]
    if len(rows) != 1:
        raise ValueError(f"Expected one metadata row for {clip}, found {len(rows)}")

    directory = data / "clips" / clip
    seed = output / "seeds" / f"{clip}.png"
    for control in {control for mode in modes for control in CONTROLS[mode]}:
        check_media(directory / f"{control}.mp4", b"ftyp", 4)
    if "i2v" in modes:
        video = directory / "rgb.mp4"
        check_media(video, b"ftyp", 4)
        import cv2  # Only the seed-image route decodes the original RGB video.

        capture = cv2.VideoCapture(str(video))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            raise ValueError(f"Could not decode the first frame of {video}")
        seed.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(seed), frame):
            raise ValueError(f"Could not write the seed frame to {seed}")
    return clip, rows[0]["caption"], seed, directory


def check_media(path, signature, offset):
    with path.open("rb") as stream:
        stream.seek(offset)
        if stream.read(len(signature)) != signature:
            raise ValueError(f"Expected materialized media at {path}")


def read_fixture(path, output):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    clip = fixture["clip"]
    check_clip_name(clip)
    inputs = output / "inputs" / clip
    inputs.mkdir(parents=True, exist_ok=True)
    for name in ("seed.png", "seg.mp4", "depth.mp4"):
        dest = inputs / name
        data = base64.b64decode(fixture["files"][name], validate=True)
        if name.endswith(".mp4") and data[4:8] != b"ftyp":
            raise ValueError(f"Invalid MP4 in fixture: {name}")
        if name.endswith(".png") and not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG in fixture: {name}")
        dest.write_bytes(data)
    return clip, fixture["caption"], inputs / "seed.png", inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--dataset-dir", type=Path, help="Public Bonsai dataset root containing metadata.csv and clips/"
    )
    source.add_argument("--fixture", type=Path, help="Packaged synthetic preparation-fixture.json")
    parser.add_argument("--clip", help="Clip identifier in metadata.csv (dataset input only)")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if bool(args.dataset_dir) != bool(args.clip):
        parser.error("--clip is required with --dataset-dir and is not used with --fixture")

    if args.fixture:
        clip, caption, seed, directory = read_fixture(args.fixture, output)
    else:
        clip, caption, seed, directory = read_dataset_clip(args.dataset_dir.resolve(), args.clip, args.modes, output)
    if not caption.strip():
        raise ValueError(f"Missing caption for {clip}")
    specs = output / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        request = make_request(clip, caption, mode, seed, directory)
        dest = specs / f"{request['name']}.json"
        dest.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        print(dest)


if __name__ == "__main__":
    main()

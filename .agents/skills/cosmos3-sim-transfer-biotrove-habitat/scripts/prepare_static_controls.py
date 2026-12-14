#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare static BioTrove controls for Cosmos3-Nano-Sim-Transfer.

This is an experimental image-to-video bridge. The model is video-to-video:
it receives one control video and generates an RGB video. It does not receive
the source image directly.
"""

# Skill note (not in the source): the docstring named the pre-release build of the model in two places;
# the public checkpoint is nvidia/Cosmos3-Nano-Sim-Transfer. The code below is unchanged.

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


CANVASES = {
    "16,9": (832, 480),
    "4,3": (736, 544),
    "1,1": (640, 640),
    "3,4": (544, 736),
    "9,16": (480, 832),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-maps", type=Path)
    parser.add_argument("--seg-maps", type=Path)
    parser.add_argument("--aspect-ratio", choices=CANVASES, default="3,4")
    parser.add_argument("--frames", type=int, default=121)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--sample-ids",
        nargs="*",
        help="Filename stems to prepare. Omit to prepare every image in --images.",
    )
    parser.add_argument("--edge-low", type=int, default=80)
    parser.add_argument("--edge-high", type=int, default=180)
    parser.add_argument("--blur-kernel", type=int, default=31)
    parser.add_argument(
        "--captions",
        type=Path,
        help="JSONL with sample_id and prompt. Overrides --prompt per image.",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "A biologically plausible moth in a natural outdoor habitat, "
            "realistic macro photography, intact wings and antennae, detailed "
            "specimen morphology, natural lighting."
        ),
    )
    return parser.parse_args()


def load_captions(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    captions = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        captions[str(record["sample_id"])] = record["prompt"]
    return captions


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def letterbox(image: np.ndarray, width: int, height: int, *, nearest: bool = False) -> np.ndarray:
    source_h, source_w = image.shape[:2]
    scale = min(width / source_w, height / source_h)
    resized_w = max(1, round(source_w * scale))
    resized_h = max(1, round(source_h * scale))
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - resized_w) // 2
    y = (height - resized_h) // 2
    canvas[y : y + resized_h, x : x + resized_w] = resized
    return canvas


def matching_map(directory: Path | None, stem: str) -> Path | None:
    if directory is None:
        return None
    matches = sorted(path for path in directory.glob(f"{stem}.*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if len(matches) > 1:
        raise ValueError(f"More than one map matches {stem!r} in {directory}")
    return matches[0] if matches else None


def write_video(path: Path, frame: np.ndarray, frames: int, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {path}")
    try:
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(path))
    decoded = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    decoded_fps = capture.get(cv2.CAP_PROP_FPS)
    decoded_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    decoded_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if (decoded, decoded_w, decoded_h) != (frames, width, height) or abs(decoded_fps - fps) > 0.01:
        raise RuntimeError(
            f"Video validation failed for {path}: "
            f"frames={decoded}, fps={decoded_fps}, size={decoded_w}x{decoded_h}"
        )


def make_spec(
    *,
    name: str,
    modality: str,
    control_path: Path,
    specs_dir: Path,
    prompt: str,
    aspect_ratio: str,
    frames: int,
    fps: int,
) -> dict:
    relative_control = control_path.relative_to(specs_dir.parent)
    return {
        "name": f"{name}_{modality}",
        "model_mode": "video2video",
        "prompt": prompt,
        "resolution": "480",
        "aspect_ratio": aspect_ratio,
        "num_frames": frames,
        "max_frames": frames,
        "fps": fps,
        "autoregressive": True,
        "num_steps": 4,
        "guidance": 1.0,
        "control_guidance": 1.0,
        "shift": 5.0,
        "num_first_chunk_conditional_frames": 0,
        "share_vision_temporal_positions": True,
        "emphasize_control_in_prompt": False,
        "negative_metadata_mode": "none",
        "negative_prompt_keep_metadata": False,
        "show_control_condition": False,
        "show_input": False,
        "prompt_upsampling": False,
        "num_video_frames_per_chunk": frames,
        "num_conditional_frames": 0,
        modality: {"control_path": f"../{relative_control.as_posix()}"},
    }


def main() -> None:
    args = parse_args()
    if args.frames < 1 or args.fps < 1:
        raise ValueError("--frames and --fps must be positive")
    if args.blur_kernel < 3 or args.blur_kernel % 2 == 0:
        raise ValueError("--blur-kernel must be an odd integer >= 3")

    width, height = CANVASES[args.aspect_ratio]
    images = sorted(path for path in args.images.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if args.sample_ids:
        wanted = list(dict.fromkeys(args.sample_ids))
        by_stem = {path.stem: path for path in images}
        missing = [stem for stem in wanted if stem not in by_stem]
        if missing:
            raise FileNotFoundError(f"Images not found in {args.images}: {', '.join(missing)}")
        images = [by_stem[stem] for stem in wanted]
    elif args.max_samples is not None:
        images = images[: args.max_samples]
    if not images:
        raise FileNotFoundError(f"No supported images found in {args.images}")

    specs_dir = args.output / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.jsonl"
    captions = load_captions(args.captions)

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for image_path in images:
            prompt = captions.get(image_path.stem, args.prompt)
            source = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if source is None:
                raise ValueError(f"Could not decode {image_path}")
            prepared_rgb = letterbox(source, width, height)
            gray = cv2.cvtColor(prepared_rgb, cv2.COLOR_BGR2GRAY)
            edge_gray = cv2.Canny(gray, args.edge_low, args.edge_high)
            edge = cv2.cvtColor(edge_gray, cv2.COLOR_GRAY2BGR)
            blur = cv2.GaussianBlur(prepared_rgb, (args.blur_kernel, args.blur_kernel), 0)

            controls: dict[str, np.ndarray] = {"edge": edge, "blur": blur}
            source_maps: dict[str, str | None] = {"edge": None, "blur": None}
            for modality, directory in (("depth", args.depth_maps), ("seg", args.seg_maps)):
                map_path = matching_map(directory, image_path.stem)
                if map_path is None:
                    continue
                control = cv2.imread(str(map_path), cv2.IMREAD_COLOR)
                if control is None:
                    raise ValueError(f"Could not decode {map_path}")
                controls[modality] = letterbox(control, width, height, nearest=modality == "seg")
                source_maps[modality] = str(map_path.resolve())

            spec_paths: dict[str, str] = {}
            control_paths: dict[str, str] = {}
            for modality, control in controls.items():
                control_path = args.output / "controls" / modality / f"{image_path.stem}.mp4"
                write_video(control_path, control, args.frames, args.fps)
                spec = make_spec(
                    name=image_path.stem,
                    modality=modality,
                    control_path=control_path,
                    specs_dir=specs_dir,
                    prompt=prompt,
                    aspect_ratio=args.aspect_ratio,
                    frames=args.frames,
                    fps=args.fps,
                )
                spec_path = specs_dir / f"{image_path.stem}_{modality}.json"
                spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
                spec_paths[modality] = str(spec_path.resolve())
                control_paths[modality] = str(control_path.resolve())

            source_h, source_w = source.shape[:2]
            manifest.write(
                json.dumps(
                    {
                        "sample_id": image_path.stem,
                        "source_path": str(image_path.resolve()),
                        "source_sha256": sha256(image_path),
                        "source_width": source_w,
                        "source_height": source_h,
                        "canvas_width": width,
                        "canvas_height": height,
                        "aspect_ratio": args.aspect_ratio,
                        "frames": args.frames,
                        "fps": args.fps,
                        "prompt": prompt,
                        "source_maps": source_maps,
                        "control_paths": control_paths,
                        "spec_paths": spec_paths,
                    }
                )
                + "\n"
            )
            print(f"Prepared {image_path.name}: {', '.join(controls)}")

    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

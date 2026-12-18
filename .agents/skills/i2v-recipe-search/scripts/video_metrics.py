#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compare aligned decoded RGB videos without changing either artifact.

Requires av and numpy in the analysis environment, not the inference environment.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import av
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def psnr(mse: float) -> float | None:
    """Represent infinite PSNR as null in strict JSON; exact_match disambiguates."""
    return None if mse == 0 else 10 * math.log10(255**2 / mse)


def compare(
    reference: Path,
    candidate: Path,
    expected: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if expected is not None:
        if not isinstance(expected, dict) or set(expected) != {"width", "height", "frames", "fps"}:
            raise ValueError("Expected format needs width, height, frames, and fps")
        for key in ("width", "height", "frames"):
            if type(expected[key]) is not int or expected[key] <= 0:
                raise ValueError(f"expected.{key}: must be a positive integer")
        expected_fps = expected["fps"]
        if (
            isinstance(expected_fps, bool)
            or not isinstance(expected_fps, (int, float))
            or not math.isfinite(expected_fps)
            or expected_fps <= 0
        ):
            raise ValueError("expected.fps: must be a finite positive number")
    rows: list[dict[str, Any]] = []
    with av.open(str(reference)) as left, av.open(str(candidate)) as right:
        if not left.streams.video or not right.streams.video:
            raise ValueError("Both artifacts must contain a video stream")
        first, second = left.streams.video[0], right.streams.video[0]
        if first.average_rate is None or second.average_rate is None:
            raise ValueError("Both videos require an explicit frame rate")
        fps = float(first.average_rate)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid reference frame rate")
        if (first.width, first.height) != (second.width, second.height):
            raise ValueError("Reference and candidate dimensions differ")
        if not math.isclose(fps, float(second.average_rate), rel_tol=0, abs_tol=1e-6):
            raise ValueError("Reference and candidate frame rates differ")
        if expected is not None:
            if (first.width, first.height) != (expected["width"], expected["height"]):
                raise ValueError("Videos do not match the requested dimensions")
            if not math.isclose(fps, float(expected["fps"]), rel_tol=0, abs_tol=1e-6):
                raise ValueError("Videos do not match the requested FPS")
        origins: tuple[float, float] | None = None
        for index, pair in enumerate(itertools.zip_longest(left.decode(video=0), right.decode(video=0))):
            a, b = pair
            if a is None or b is None:
                raise ValueError("Reference and candidate frame counts differ")
            if a.time is None or b.time is None:
                raise ValueError(f"Missing timestamp at frame {index}")
            times = float(a.time), float(b.time)
            if origins is None:
                origins = times
            normalized = times[0] - origins[0], times[1] - origins[1]
            # Containers can quantize timestamps (e.g. Matroska to milliseconds).
            tolerance = max(1e-5, float(a.time_base), float(b.time_base))
            if tolerance >= 1 / fps:
                raise ValueError("Timestamp precision is insufficient for frame alignment")
            if any(abs(t - index / fps) > tolerance + 1e-6 for t in normalized):
                raise ValueError(f"Irregular or unaligned timestamp at frame {index}")
            if (a.width, a.height, b.width, b.height) != (first.width, first.height, first.width, first.height):
                raise ValueError(f"Decoded dimensions changed at frame {index}")
            delta = a.to_ndarray(format="rgb24").astype(np.float64) - b.to_ndarray(format="rgb24")
            mse = float(np.mean(delta * delta))
            rows.append({"frame": index, "time_seconds": normalized[0], "mse": mse, "psnr_db": psnr(mse)})
        if not rows:
            raise ValueError("Empty video")
        if expected is not None and len(rows) != expected["frames"]:
            raise ValueError("Videos do not match the requested frame count")
        mse = math.fsum(row["mse"] for row in rows) / len(rows)
        later = math.fsum(row["mse"] for row in rows[1:]) / (len(rows) - 1) if len(rows) > 1 else None
        result = {
            "reference_sha256": sha256(reference),
            "candidate_sha256": sha256(candidate),
            "mse": mse,
            "psnr_db": psnr(mse),
            "exact_match": mse == 0,
            "mse_excluding_first": later,
            "psnr_excluding_first_db": psnr(later) if later is not None else None,
            "exact_match_excluding_first": later == 0 if later is not None else None,
            "frames_compared": len(rows),
            "width": first.width,
            "height": first.height,
            "fps": fps,
            "pixel_format": "rgb24",
            "data_range": 255,
        }
    return result, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--expected", type=Path, help="JSON with width, height, frames, fps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames-csv", type=Path)
    args = parser.parse_args()
    protected = {args.reference.resolve(), args.candidate.resolve()}
    if args.expected:
        protected.add(args.expected.resolve())
    destinations = [args.output] + ([args.frames_csv] if args.frames_csv else [])
    if any(path.resolve() in protected for path in destinations):
        parser.error("Output paths cannot overwrite inputs")
    if len({path.resolve() for path in destinations}) != len(destinations):
        parser.error("JSON and CSV outputs require different paths")
    try:
        expected = json.loads(args.expected.read_text()) if args.expected else None
        result, rows = compare(args.reference, args.candidate, expected)
    except (ValueError, OSError, av.error.FFmpegError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.frames_csv:
        args.frames_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.frames_csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

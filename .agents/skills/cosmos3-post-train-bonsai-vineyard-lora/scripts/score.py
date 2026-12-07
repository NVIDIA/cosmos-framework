#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Score the two held-out vineyard generations using the metrics from Bonsai's recipe."""

import argparse
import csv
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

CLIP = "vineyard_test_021"
SAMPLE = f"{CLIP}__segdepth"
FRAMES = 61
FPS = 15


@contextmanager
def open_video(path: Path) -> Iterator[cv2.VideoCapture]:
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot decode {path}")
        fps = video.get(cv2.CAP_PROP_FPS)
        if not math.isclose(fps, FPS, abs_tol=0.01):
            raise ValueError(f"{path}: expected {FPS} fps, found {fps}")
        yield video
    finally:
        video.release()


def grey(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def perceptual_input(frame: np.ndarray) -> torch.Tensor:
    small = cv2.resize(frame, (448, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1


def measure(generated: Path, ground_truth: Path, net: torch.nn.Module) -> dict:
    scores = {"psnr": [], "ssim": [], "lpips": []}
    with open_video(generated) as prediction, open_video(ground_truth) as reference, torch.inference_mode():
        for frame_index in range(FRAMES):
            ok_pred, pred = prediction.read()
            ok_ref, ref = reference.read()
            if not (ok_pred and ok_ref):
                raise ValueError(f"Missing predicted or ground-truth frame {frame_index} for {generated}")
            if pred.shape[:2] != (720, 1280) or ref.shape[:2] != (720, 1280):
                raise ValueError(f"Frame {frame_index} must be 1280x720 in both videos")
            if frame_index % 2:
                continue
            x, y = grey(pred), grey(ref)
            mse = np.square(x.astype(np.float64) - y).mean()
            scores["psnr"].append(10 * math.log10(255**2 / max(mse, 1e-10)))
            scores["ssim"].append(structural_similarity(x, y, data_range=255))
            scores["lpips"].append(net(perceptual_input(pred), perceptual_input(ref)).item())
        if prediction.read()[0]:
            raise ValueError(f"Expected exactly {FRAMES} frames in {generated}")
    means = {name: float(np.mean(values)) for name, values in scores.items()}
    if not all(math.isfinite(v) for v in means.values()):
        raise ValueError(f"Non-finite score for {generated}")
    return {"frames": FRAMES, "fps": FPS, "width": 1280, "height": 720, **means}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    gt = args.dataset_dir / "clips" / CLIP / "rgb.mp4"
    net = lpips.LPIPS(net="alex", verbose=False).eval()
    rows = []
    for model in ("base", "lora"):
        path = args.output_dir / model / SAMPLE / "vision.mp4"
        rows.append({"clip": CLIP, "mode": "segdepth", "model": model, **measure(path, gt, net)})
    with (args.output_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "metrics.json").open("w") as f:
        json.dump({"frame_stride": 2, "results": rows}, f, indent=2, allow_nan=False)
        f.write("\n")
    for row in rows:
        print(f"{row['model']}: PSNR {row['psnr']:.2f} dB, SSIM {row['ssim']:.3f}, LPIPS {row['lpips']:.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Generate one SAM 2.1 specimen mask per image from explicit point/box prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--guidance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="facebook/sam2.1-hiera-large")
    return parser.parse_args()


def scale_xy(point: list[float], width: int, height: int) -> list[float]:
    return [point[0] * width, point[1] * height]


def main() -> None:
    args = parse_args()
    guidance = json.loads(args.guidance.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Sam2Processor.from_pretrained(args.model)
    model = Sam2Model.from_pretrained(args.model).to(device).eval()
    args.output.mkdir(parents=True, exist_ok=True)

    for sample_id, prompt in guidance.items():
        matches = [
            path
            for path in args.images.glob(f"{sample_id}.*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one image for {sample_id}, found {matches}")

        image = Image.open(matches[0]).convert("RGB")
        width, height = image.size
        positive = [scale_xy(point, width, height) for point in prompt["positive_points"]]
        negative = [scale_xy(point, width, height) for point in prompt.get("negative_points", [])]
        points = positive + negative
        labels = [1] * len(positive) + [0] * len(negative)
        box = prompt.get("box")
        boxes = None
        if box is not None:
            x1, y1 = scale_xy(box[:2], width, height)
            x2, y2 = scale_xy(box[2:], width, height)
            boxes = [[[x1, y1, x2, y2]]]

        inputs = processor(
            images=image,
            input_points=[[points]],
            input_labels=[[labels]],
            input_boxes=boxes,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            outputs = model(**inputs, multimask_output=True)

        masks = processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
        )[0][0]
        scores = outputs.iou_scores.detach().cpu()[0, 0]
        best = int(torch.argmax(scores))
        specimen = masks[best].numpy().astype(bool)

        mask_bgr = np.zeros((height, width, 3), dtype=np.uint8)
        mask_bgr[specimen] = (0, 255, 0)
        output_path = args.output / f"{sample_id}.png"
        cv2.imwrite(str(output_path), mask_bgr)
        print(
            f"{sample_id}: {output_path}, score={float(scores[best]):.3f}, "
            f"area={float(specimen.mean()):.3%}"
        )


if __name__ == "__main__":
    main()

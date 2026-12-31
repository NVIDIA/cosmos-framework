# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Opt-in image inference for upstream Diffusers pipelines.

Select this route with `python -m cosmos_framework.inference --backend diffusers`.
Keep the runtime between requests for repeated generation from the same model.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from cosmos_framework.runtime.backends.task import TaskRuntime


def generate(
    runtime: TaskRuntime,
    prompt: str,
    *,
    image: Image.Image | list[Image.Image] | None = None,
    **options: Any,
) -> list[Image.Image]:
    """Generate images for one prompt and optional, ordered reference images."""
    samples: dict[str, Any] = {"prompt": prompt}
    if image is not None:
        samples["image"] = image
    return runtime.predict(runtime.prepare_inputs(samples), **options)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Generate or edit a single image with a Diffusers pipeline.")
    parser.add_argument("--backend", choices=["diffusers"], required=True)
    parser.add_argument("--adapter", default="klein")
    parser.add_argument("--checkpoint-path", required=True, help="Local snapshot or Hub model ID")
    parser.add_argument("--revision", help="Pinned Hub revision")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path, action="append", help="Repeat in the desired reference order")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--output", "-o", type=Path, required=True, help="New PNG file")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("--output must name a new .png file")

    from cosmos_framework.runtime.backends.diffusers.backend import build_diffusers

    images: list[Image.Image] = []
    for path in args.image or []:
        with Image.open(path) as reference:
            images.append(reference.convert("RGB"))
    runtime = build_diffusers(
        backend=args.backend,
        adapter=args.adapter,
        pretrained_model_name_or_path=args.checkpoint_path,
        task="image-to-image" if images else "text-to-image",
        mode="inference",
        device=args.device,
        dtype=args.dtype,
        revision=args.revision,
        local_files_only=args.local_files_only,
    )
    (output,) = generate(
        runtime,
        args.prompt,
        image=images or None,
        width=args.width,
        height=args.height,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        output.save(stream, format="PNG")

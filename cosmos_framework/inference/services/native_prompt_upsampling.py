# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native (in-model) V4.2 prompt upsampling for the standalone route (``OmniMoTModel`` / ``OmniInference`` glue)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist

from cosmos_framework.inference.preprocessing.omni_requests import ModelMode
from cosmos_framework.inference.preprocessing.prompts import _parse_json_object_prompt
from cosmos_framework.inference.preprocessing.resolution_presets import (
    IMAGE_RES_SIZE_INFO,
    VIDEO_RES_SIZE_INFO,
)
from cosmos_framework.inference.services.prompts import build_messages, clean_response
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
    from cosmos_framework.parallelism.mesh import ParallelDims

UpsampleTask = Literal["t2i", "t2v", "i2v"]  # packages/cosmos3/cosmos3/inference.py:105


def infer_native_upsample_task(
    sample: OmniSampleArgs,
    *,
    has_image: bool,
    has_video: bool,
    has_conditioning: bool,
    has_upsampling_image: bool,
    has_visual_tower: bool,
) -> UpsampleTask | None:
    """The native V4.2 upsample task of one request or ``None`` (``_infer_native_prompt_upsampling_tasks`` at B=1)."""
    if has_image == has_video:
        return None
    if sample.model_mode.is_action or not sample.native_prompt_upsampling:
        return None
    if _parse_json_object_prompt(sample.prompt) is not None:
        log.debug("Skipping native prompt upsampling for sample 0")
        return None
    if has_image:
        return None if has_conditioning else "t2i"
    # legacy: packages/cosmos3/cosmos3/inference.py:_infer_native_prompt_upsampling_tasks (a51298a600c)
    if sample.model_mode == ModelMode.VIDEO2VIDEO:
        return None
    if not has_conditioning:
        return "t2v"
    if not has_upsampling_image:
        raise ValueError(
            "I2V prompt upsampling requires '_prompt_upsampling_images' with one VLM-ready image per caption."
        )
    if not has_visual_tower:
        raise ValueError("I2V prompt upsampling requires the reasoner LM to have a visual tower (include_visual=True)")
    return "i2v"


def extract_upsample_video_specs(
    task: UpsampleTask, *, height: int, width: int, num_frames: int, fps: float
) -> tuple[str, int, int, int | None, int | None]:
    """The V4.2 template specs ``(aspect_ratio, resolution_w, resolution_h, fps, duration_secs)`` of a geometry."""
    if task == "t2i":
        res_info, res_info_name = IMAGE_RES_SIZE_INFO, "IMAGE_RES_SIZE_INFO"
    else:
        res_info, res_info_name = VIDEO_RES_SIZE_INFO, "VIDEO_RES_SIZE_INFO"
    h, w = int(height), int(width)
    aspect_ratio = next(
        (
            ar
            for ar_map in res_info.values()
            for ar, (target_w, target_h) in ar_map.items()
            if (target_w, target_h) == (w, h)
        ),
        None,
    )
    if aspect_ratio is None:
        raise ValueError(
            f"Cannot infer aspect_ratio for upsample task={task!r}: vision tensor has "
            f"(W={w}, H={h}) which is not a canonical entry in {res_info_name}. "
            "Use a supported (resolution, aspect_ratio) combination from "
            "cosmos_framework.datasets.generator.utils, or pass explicit specs to "
            "`upsample_captions(...)`."
        )
    if task == "t2i":
        return aspect_ratio, w, h, None, None
    fps_int = int(fps)
    if fps_int <= 0:
        raise ValueError(f"upsample task={task!r}: conditioning_fps must be positive; got {fps_int}.")
    return aspect_ratio, w, h, fps_int, max(1, int(num_frames) // fps_int)


def broadcast_outputs_to_parallel_groups(parallel_dims: ParallelDims | None, outputs: list[str]) -> list[str]:
    """Pin ``outputs`` to the lowest-numbered rank's value within each CP, then CFGP, group; a no-op without them."""
    if parallel_dims is None:
        return outputs
    for enabled, mesh in (
        (parallel_dims.cp_enabled, parallel_dims.cp_mesh),
        (parallel_dims.cfgp_enabled, parallel_dims.cfgp_mesh),
    ):
        if enabled and mesh is not None:
            bucket = [outputs]
            dist.broadcast_object_list(bucket, group=mesh.get_group(), group_src=0)
            outputs = bucket[0]
    return outputs


@torch.no_grad()
def generate_reasoner_text(
    pipeline: Any,
    prompts: list[str],
    max_new_tokens: int,
    *,
    prompt_builder: Callable[[str], list[dict[str, Any]]] | None = None,
    images: list[Any] | None = None,
    do_sample: bool = False,
    temperature: float | None = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: int | None = None,
) -> list[str]:
    """Generate text with the reasoner tower alone, one prompt at a time (``OmniMoTModel.generate_reasoner_text``)."""
    if images is not None:
        if len(images) != len(prompts):
            raise ValueError(
                f"generate_reasoner_text: media length ({len(images)}) "
                f"must equal `inputs` length ({len(prompts)}) for the "
                "vision-conditioned flow."
            )
        raise ValueError("I2V prompt upsampling requires the reasoner LM to have a visual tower (include_visual=True)")
    eos_raw = pipeline.special_tokens.get("eos_token_id")
    eos_id = int(eos_raw) if eos_raw is not None else None
    pad_raw = getattr(pipeline.text_tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = eos_raw
    pad_id = int(pad_raw) if pad_raw is not None else None
    device = pipeline.device
    outputs = []
    for prompt in prompts:
        if not prompt or not prompt.strip():
            outputs.append(prompt)
            continue
        messages = prompt_builder(prompt) if prompt_builder is not None else [{"role": "user", "content": prompt}]
        system_prompt = None
        user_text = prompt
        if messages:
            first, last = messages[0], messages[-1]
            if first.get("role") == "system" and isinstance(first.get("content"), str):
                system_prompt = first["content"]
            if last.get("role") == "user" and isinstance(last.get("content"), str):
                user_text = last["content"]
        prompt_ids = torch.tensor(
            [pipeline.tokenize_caption(user_text, system_prompt=system_prompt)], dtype=torch.long, device=device
        )
        out_ids = pipeline.net.generate_reasoner_text(
            input_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            do_sample=do_sample,
            temperature=temperature if temperature is not None else 1.0,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            return_only_new_tokens=True,
        )
        assert out_ids.ndim == 2 and out_ids.shape[0] == 1, (
            f"generate_reasoner_text returned unexpected shape: {tuple(out_ids.shape)}"
        )
        result = pipeline.text_tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True).strip()
        outputs.append(result if result else prompt)
    return broadcast_outputs_to_parallel_groups(pipeline.parallel_dims, outputs)


@torch.no_grad()
def upsample_captions(
    pipeline: Any,
    captions: list[str],
    max_new_tokens: int,
    *,
    task: str = "t2v",
    aspect_ratio: str,
    resolution_w: int,
    resolution_h: int,
    fps: int | None = None,
    duration_secs: int | None = None,
    images: list[Any] | None = None,
    do_sample: bool = False,
    temperature: float | None = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: int | None = None,
) -> list[str]:
    """Expand each caption with the V4.2 template, then clean and restamp it (``OmniMoTModel.upsample_captions``)."""
    if task != "i2v" and images is not None:
        log.warning(f"upsample_captions(task={task!r}) received `images` but only task='i2v' uses them; ignoring.")
        images = None
    raw_outputs = generate_reasoner_text(
        pipeline,
        captions,
        max_new_tokens=max_new_tokens,
        prompt_builder=lambda description: build_messages(
            task=task,
            description=description,
            aspect_ratio=aspect_ratio,
            resolution_w=resolution_w,
            resolution_h=resolution_h,
            fps=fps,
            duration_secs=duration_secs,
        ),
        images=images,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        seed=seed,
    )
    cleaned_outputs = []
    n_stripped = 0
    for raw, original in zip(raw_outputs, captions):
        cleaned_text, clean_info = clean_response(raw)
        if not clean_info["was_clean"]:
            n_stripped += 1
        if not cleaned_text.strip():
            cleaned_text = original
        if duration_secs is not None:
            obj = json.loads(cleaned_text.removeprefix("```json").removesuffix("```").strip())
            assert isinstance(obj, dict), f"JSON parsing failed with error: {type(obj)}"
            obj["duration"] = f"{duration_secs}s"
            cleaned_text = json.dumps(obj)
        cleaned_outputs.append(cleaned_text)
    if n_stripped:
        log.info(
            f"upsample_captions(task={task!r}, n={len(raw_outputs)}): thinking-stripped={n_stripped}",
            rank0_only=False,
        )
    return cleaned_outputs


def apply_native_prompt_upsampling(
    pipeline: Any,
    captions: list[str],
    sample: OmniSampleArgs,
    *,
    task: UpsampleTask,
    height: int,
    width: int,
    num_frames: int,
    image: Any = None,
) -> list[str]:
    """Rewrite one request's conditional captions with the reasoner upsampler (``_maybe_apply_prompt_upsampling``)."""
    if task not in {"t2v", "t2i", "i2v"}:
        raise ValueError(f"upsample_task must be one of {{'t2v', 't2i', 'i2v'}} or None; got {task!r}.")
    start = time.time()
    log.info(
        "Prompt upsampling options: "
        f"task={task}, "
        f"max_new_tokens={sample.prompt_upsampler_max_tokens}, "
        f"temperature={sample.prompt_upsampler_temperature}, "
        f"top_k={sample.prompt_upsampler_top_k}, "
        f"top_p={sample.prompt_upsampler_top_p}, "
        f"repetition_penalty={sample.prompt_upsampler_repetition_penalty}, "
        f"presence_penalty={sample.prompt_upsampler_presence_penalty}, "
        f"seed={sample.prompt_upsampler_seed}",
        rank0_only=False,
    )
    upsample, images = upsample_captions, None
    if task == "i2v":
        # The image-conditioned prefill (vlm_processor) is the pipeline's own implementation, the one its
        # generate_samples_from_batch runs; one VLM-ready image per caption (``_extract_upsample_conditioning_images``).
        from cosmos_framework.inference.services.prompt_upsampling import (
            upsample_captions as upsample,
        )

        if image is None:
            raise ValueError(
                "I2V prompt upsampling requires '_prompt_upsampling_images' with one VLM-ready image per caption."
            )
        images = [image.copy() for _ in captions]
    aspect_ratio, resolution_w, resolution_h, fps, duration_secs = extract_upsample_video_specs(
        task, height=height, width=width, num_frames=num_frames, fps=float(sample.fps)
    )
    log.info(
        f"Prompt upsampling specs: aspect_ratio={aspect_ratio!r}, "
        f"resolution_w={resolution_w}, resolution_h={resolution_h}, "
        f"fps={fps}, duration_secs={duration_secs}",
        rank0_only=False,
    )
    upsampled = upsample(
        pipeline,
        captions,
        max_new_tokens=sample.prompt_upsampler_max_tokens,
        task=task,
        aspect_ratio=aspect_ratio,
        resolution_w=resolution_w,
        resolution_h=resolution_h,
        fps=fps,
        duration_secs=duration_secs,
        images=images,
        # legacy: projects/cosmos3/cosmos3/models/omni_mot_model.py:OmniMoTModel._maybe_apply_prompt_upsampling
        do_sample=True,
        temperature=sample.prompt_upsampler_temperature,
        top_k=sample.prompt_upsampler_top_k,
        top_p=sample.prompt_upsampler_top_p,
        repetition_penalty=sample.prompt_upsampler_repetition_penalty,
        presence_penalty=sample.prompt_upsampler_presence_penalty,
        seed=sample.prompt_upsampler_seed,
    )
    log.info(f"Prompt upsampling took {time.time() - start:.2f} seconds", rank0_only=False)
    return upsampled

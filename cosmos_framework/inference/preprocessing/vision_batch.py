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
"""Non-mutating adaptation of training captions and first frames for sampling."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.data.sequence_packing import SequencePlan


def prepare_vision_batch(
    data_batch: Mapping[str, Any],
    *,
    mode: str,
    count: int,
    height: int,
    width: int,
    num_frames: int,
    caption_key: str = "ai_caption",
    conditioning_key: str | None = None,
) -> dict[str, Any]:
    """Return the executor's prompt / conditioning arguments for T2I, T2V or I2V from a single-view training batch."""
    if mode not in {"text2image", "text2video", "image2video"}:
        raise ValueError("Vision sampling supports text2image, text2video and image2video only.")
    if count < 1 or height < 1 or width < 1 or num_frames < 1:
        raise ValueError("Sample count and output dimensions must be positive.")
    if (mode == "text2image") != (num_frames == 1):
        raise ValueError("T2I requires one frame; T2V/I2V require more than one frame.")
    for key in ("num_vision_items_per_sample", "sample_n_views"):
        metadata = data_batch.get(key)
        if metadata is not None:
            try:
                counts = torch.as_tensor(metadata)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Batch {key!r} must describe single-view, single-item samples.") from error
            if counts.numel() == 0 or not torch.all(counts == 1):
                raise ValueError(f"Batch {key!r} indicates unsupported multi-view or multi-item samples.")

    def captions(key: str) -> list[str]:
        values = data_batch.get(key)
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, Sequence) or len(values) < count:
            raise ValueError(f"Batch {key!r} must contain at least {count} captions.")
        selected = list(values[:count])
        if not all(isinstance(value, str) for value in selected):
            raise ValueError(f"Batch {key!r} must contain plain caption strings.")
        return selected

    prompts = captions(caption_key)
    negative_key = "neg_" + caption_key
    negatives = captions(negative_key) if negative_key in data_batch else None
    conditions: list[torch.Tensor | None] = [None] * count
    if mode == "image2video":
        if conditioning_key is None:
            raise ValueError("I2V requires an explicit training image/video conditioning key.")
        media = data_batch.get(conditioning_key)
        if isinstance(media, torch.Tensor):
            if media.ndim not in (4, 5):
                raise ValueError("Batched conditioning must have shape [B,3,H,W] or [B,3,T,H,W].")
        elif not isinstance(media, Sequence):
            raise ValueError(f"Batch {conditioning_key!r} must contain image/video tensors.")
        if len(media) < count:
            raise ValueError("Each selected caption requires a conditioning image/video.")
        for index, value in enumerate(media[:count]):
            if not isinstance(value, torch.Tensor):
                raise ValueError("I2V requires one tensor per sample; nested multi-view batches are unsupported.")
            if value.ndim == 5 and value.shape[0] == 1:
                value = value[0]
            if value.ndim == 4 and value.shape[1] > 0:
                value = value[:, 0]
            if value.shape != (3, height, width):
                raise ValueError("The first conditioning frame must match the requested [3,height,width].")
            if value.dtype == torch.uint8:
                image = value.detach().float() / 127.5 - 1.0
            elif value.is_floating_point():
                image = value.detach().float().clone()
            else:
                raise ValueError("Conditioning pixels must be uint8 or normalized floating-point values.")
            if not torch.isfinite(image).all() or image.min() < -1 or image.max() > 1:
                raise ValueError("Floating conditioning pixels must be finite and in [-1,1].")
            conditions[index] = image.contiguous()
    return {"prompts": prompts, "negative_prompts": negatives, "conditioning_images": conditions}


def build_conditioned_video_batch(
    conditioning_frames: torch.Tensor,
    condition_frames_vision: list[int],
    w: int,
    h: int,
    num_frames: int,
    fps: float,
    batch_size: int = 1,
) -> dict:
    """Build a data batch with conditioning frames and sequence plans for generation (legacy: vision.py:240).

    The conditioning frames (``[3,T_cond,H,W]`` in ``[-1, 1]``) fill the first frames of a zero video and the last
    conditioning frame is repeated over the rest; the resident callers (FlowEdit renderer) pass the batch to
    ``generate_batch`` with their own captions.
    """
    t_cond = conditioning_frames.shape[1]
    video_data = torch.zeros(1, 3, num_frames, h, w, dtype=torch.bfloat16)  # [1,3,num_frames,h,w]
    t_fill = min(t_cond, num_frames)
    video_data[0, :, :t_fill, :, :] = conditioning_frames[:, :t_fill, :, :].to(dtype=torch.bfloat16)  # [3,t_fill,h,w]
    if t_fill < num_frames:
        video_data[0, :, t_fill:, :, :] = video_data[0, :, t_fill - 1 : t_fill, :, :].expand(
            -1, num_frames - t_fill, -1, -1
        )  # [3,num_frames-t_fill,h,w]
    video_list = [video_data.cuda() for _ in range(batch_size)]  # list of [1,3,num_frames,h,w]
    image_size = [torch.tensor([[h, w, h, w]], dtype=torch.float32).cuda() for _ in range(batch_size)]  # list of [1,4]
    sequence_plans = [
        SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=list(condition_frames_vision))
        for _ in range(batch_size)
    ]
    return {
        "dataset_name": "video_data",
        "video": video_list,
        "image_size": image_size,
        "t5_text_embeddings": torch.randn(batch_size, 512, 1024).cuda().to(dtype=torch.bfloat16),  # [B,512,1024]
        "fps": torch.full((batch_size,), float(fps)).cuda(),  # [B]
        "conditioning_fps": torch.full((batch_size,), float(fps)).cuda(),  # [B]
        "num_frames": torch.full((batch_size,), num_frames).cuda(),  # [B]
        "is_preprocessed": True,
        "sequence_plan": sequence_plans,
    }

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The request-prompt arm of the one-shot multiview path (G1, 2026-10-31; legacy ``multiview.load_caption_from_data=false``,
the default).

Legacy T_mv dispatch (``packages/cosmos3/cosmos3/inference.py:4018-4037``): a multiview sample without
``load_caption_from_data`` is refused on a per-view-caption checkpoint (:4029-4037, the message below verbatim) and otherwise
takes the generic path -- ``get_sample_data`` :2221 -> ``_get_multiview_sample_data(sample_args, model)`` :1904-2142 with
``view_prompts=None``: the condition frames at the request geometry (``_get_multiview_condition_pixel_frames``), the control
frames only for a transfer request (:1974-1975, ``max_frames = sample_args.num_frames``), one target item (hint-less) or
``[control, target]`` (transfer), the merged prompt of ``_get_prompt_sample_data`` (:2126) with the control-emphasis sentence of a
transfer request (:2127-2141), ``system_prompt = _SYSTEM_PROMPT_TRANSFER`` for a transfer request and no key otherwise
(:2050-2054); ``generate_samples_from_batch`` then ``_save_multiview_sample`` (:3298-3379) without a ``caption_chunks`` entry.

On the route the same steps run through the RF-032-MV modules (``multiview`` + ``prompts``) and become the executor's
``control=`` / ``multiview=`` entries exactly as the caption-chunk arm's (``multiview_entries.control_entry`` /
``multiview_entry``); ``chunk`` and ``manifest`` are ``None`` (no caption chunk, no ``caption_chunks`` in the manifest).
"""

from __future__ import annotations

from typing import Any

from cosmos_framework.data.reasoner.processors.qwen3_vl import _SYSTEM_PROMPT_TRANSFER
from cosmos_framework.inference.preprocessing import causal_view_captions, multiview_captions
from cosmos_framework.inference.preprocessing import multiview as multiview_inputs
from cosmos_framework.inference.preprocessing.multiview_entries import (
    MultiviewEntries,
    control_entry,
    multiview_entry,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.inference.preprocessing.prompts import _get_prompt_sample_data

# inference.py:4029-4037, verbatim: the one-shot path on a checkpoint that tokenizes one caption per camera.
PER_VIEW_PROMPT_REFUSAL = (
    "This checkpoint tokenizes one caption per camera (separate_view_text_tokenization), "
    "which inference assembles from the per-camera caption files. Run with --load-caption-from-data, or "
    "use a checkpoint trained on a single merged prompt."
)


def prompt_generation_entries(
    sample: OmniSampleArgs,
    prompt_port: Any,
    *,
    per_view_captions: bool,
    temporal_compression_factor: int,
    num_view_embeddings: int,
    device: Any,
    video_loader: Any = None,
    image_loader: Any = None,
) -> MultiviewEntries:
    """The one-shot multiview sample driven by the request prompt (see the module docstring)."""
    assert sample.multiview is not None and not sample.multiview.load_caption_from_data
    if sample.multiview.has_editing_instructions:
        return editing_generation_entries(
            sample,
            prompt_port,
            per_view_captions=per_view_captions,
            num_view_embeddings=num_view_embeddings,
            device=device,
        )
    if per_view_captions:
        raise ValueError(PER_VIEW_PROMPT_REFUSAL)
    # :1478-1541 at the request geometry; :1974-1975 the control frames (loaded by the items builder for a transfer request)
    condition_frames = multiview_inputs.multiview_condition_frames(
        sample,
        temporal_compression_factor=temporal_compression_factor,
        video_loader=video_loader,
        image_loader=image_loader,
    )
    # Joint requests keep LiDAR on the separate admission path, as the caption-file arm does.
    camera_sample = sample.model_copy(update={"lidar": None}) if sample.is_joint_cam_lidar_transfer else sample
    inputs = multiview_inputs.multiview_sample_inputs(
        camera_sample,
        condition_frames=condition_frames,
        control_frames=None
        if not sample.transfer_hints
        else multiview_inputs.multiview_control_frames(
            camera_sample, num_frames=sample.num_frames, video_loader=video_loader, image_loader=image_loader
        ),
        num_view_embeddings=num_view_embeddings,
        device=device,
    )
    # :2126 the merged prompt (templates, the neg_ key); :2127-2141 the emphasis sentence of a transfer request
    prompt_data = dict(_get_prompt_sample_data(sample, prompt_port, h=inputs.height, w=inputs.width, device=device))
    emphasis = multiview_captions.control_emphasis(sample)
    if sample.is_joint_cam_lidar_transfer and sample.emphasize_control_in_prompt:
        emphasis = causal_view_captions.JOINT_CAMERA_LIDAR_CONTROL_EMPHASIS
    if emphasis is not None:
        prompt_data[prompt_port.input_caption_key] = [
            caption.rstrip() + emphasis for caption in prompt_data[prompt_port.input_caption_key]
        ]
    # :2050-2054 -- a transfer request's batch carries the Transfer system prompt; a hint-less batch carries no key
    system_prompt = _SYSTEM_PROMPT_TRANSFER if sample.transfer_hints else sample.system_prompt
    return MultiviewEntries(
        chunk=None,
        sample=sample,
        inputs=inputs,
        captions=None,
        prompt_data=prompt_data,
        system_prompt=system_prompt,
        control=control_entry(inputs, sample),
        multiview=multiview_entry(inputs, frames_per_view=inputs.num_frames_per_view, captions=None),
        manifest=None,
    )


# legacy inference.py (1326aefc3ec) :4370-4374, verbatim
EDITING_PER_VIEW_REFUSAL = "Multiview editing requires a checkpoint trained with per-view captions."


def editing_generation_entries(
    sample: OmniSampleArgs,
    prompt_port: Any,
    *,
    per_view_captions: bool,
    num_view_embeddings: int,
    device: Any,
) -> MultiviewEntries:
    """AV multiview editing (legacy 1326aefc3ec: ``_get_multiview_sample_data`` editing arm + ``_set_multiview_editing_captions``).

    The request's per-camera source videos, decoded at the resolved ``source_frame_indices``, are the one camera-major
    control item (weight 1.0; ``num_vision_items_per_sample`` 2 through the control entry); the targets carry no
    condition frames; the batch's system prompt is the AV editing prompt. Every camera's instruction is labelled with its
    camera header exactly as training's merged-caption dataloader labels captions (``label_view_captions`` /
    ``view_caption_texts``) and formatted per view (``multiview_captions.per_view_captions``, no control emphasis: an
    editing request has no transfer hint); the request's negative prompt is dropped (legacy pops the ``neg_`` key). A
    checkpoint that reads one merged prompt is refused (legacy :4370).
    """
    assert sample.multiview is not None and sample.multiview.has_editing_instructions
    if not per_view_captions:
        raise ValueError(EDITING_PER_VIEW_REFUSAL)
    from cosmos_framework.datasets.generator.multiview.caption_chunks import (
        label_view_captions,
        view_caption_texts,
    )

    views = sample.multiview.views
    inputs = multiview_inputs.multiview_sample_inputs(
        sample,
        condition_frames=[None] * len(views),
        control_frames=multiview_inputs.multiview_editing_frames(sample),
        num_view_embeddings=num_view_embeddings,
        device=device,
    )
    instructions = []
    for view in views:
        assert view.editing_instruction is not None
        instructions.append(view.editing_instruction)
    view_prompts = view_caption_texts(label_view_captions(instructions, camera_keys=sample.multiview.identity_keys))
    system_prompt = multiview_captions._SYSTEM_PROMPT_AV_MULTIVIEW_EDIT
    captions = multiview_captions.per_view_captions(
        sample, view_prompts, h=inputs.height, w=inputs.width, system_prompt=system_prompt
    )
    # the executor tokenizes the per-view captions; the sample prompt is the request's (empty for editing, _build_editing)
    prompt_data = {prompt_port.input_caption_key: [sample.prompt]}
    return MultiviewEntries(
        chunk=None,
        sample=sample,
        inputs=inputs,
        captions=captions,
        prompt_data=prompt_data,
        system_prompt=system_prompt,
        control=control_entry(inputs, sample),
        multiview=multiview_entry(inputs, frames_per_view=inputs.num_frames_per_view, captions=captions),
        manifest=None,
    )

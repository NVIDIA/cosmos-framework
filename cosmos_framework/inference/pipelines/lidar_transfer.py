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

"""LiDAR-only Transfer generation through the LiDAR codec and shared diffusion executor."""

import math
from typing import Any

import torch

from cosmos_framework.data.reasoner.processors.qwen3_vl import _SYSTEM_PROMPT_TRANSFER
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.multiview.caption_chunks import validate_caption_coverage
from cosmos_framework.inference.pipelines.transfer import build_control_cfg_postprocess
from cosmos_framework.inference.postprocessing.ar_multiview_joint_outputs import (
    LidarGenerationOutput,
    save_lidar_transfer_outputs,
)
from cosmos_framework.inference.preprocessing.batching import distilled_sampling_options
from cosmos_framework.inference.preprocessing.control_chunks import chunk_geometry
from cosmos_framework.inference.preprocessing.control_media import pad_temporal_frames
from cosmos_framework.inference.preprocessing.control_requests import append_control_emphasis
from cosmos_framework.inference.preprocessing.joint_sensor_requests import (
    joint_lidar_range_projection,
    joint_lidar_temporal_compression_factor,
)
from cosmos_framework.inference.preprocessing.lidar_ar_requests import (
    conform_lidar_control_width,
    joint_lidar_sweep_ids,
    load_lidar_transfer_control,
)
from cosmos_framework.inference.preprocessing.lidar_prefix import joint_lidar_condition
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey
from cosmos_framework.inference.preprocessing.prompts import get_prompt_sample_data
from cosmos_framework.inference.preprocessing.requests import SampleOutput, SampleOutputs

_LIDAR_TRANSFER_DATASET_NAME = "lidar_transfer"
# LiDAR caption files are front-wide camera captions whose frame ranges use the camera clock.
_CAMERA_FPS = 30.0


def build_lidar_transfer_batch(
    *,
    lidar_control: torch.Tensor,
    num_sweeps: int,
    lidar_fps: float,
    num_conditional_sweeps: int,
    prompt_key: str,
    prompt: str,
    negative_prompt: str | None,
    conditional_sweeps: torch.Tensor | None = None,
    control_weight: float = 1.0,
    device: str | torch.device = "cuda",
) -> dict[str, object]:
    """Build the LiDAR-only batch: ``lidar = [hdmap, target]`` and no camera stream.

    The range maps are the LiDAR modality, encoded by the LiDAR VAE, exactly as in the
    joint camera + LiDAR recipe and in training. The sample therefore has no vision items:
    routing the sweeps through ``video`` instead would hand them to the camera tokenizer
    and normalize metric ranges as if they were pixel levels.
    """
    if lidar_control.ndim != 4:
        raise ValueError(f"Expected LiDAR control [C,T,H,W], got {tuple(lidar_control.shape)}")
    if not 0 <= num_conditional_sweeps <= num_sweeps:
        raise ValueError(
            f"num_conditional_sweeps must be between 0 and num_sweeps ({num_sweeps}), got {num_conditional_sweeps}"
        )

    control = pad_temporal_frames(lidar_control.float(), num_sweeps).to(device=device)  # [3,T,H,W_model]
    target = torch.zeros_like(control)  # [3,T,H,W_model]
    if num_conditional_sweeps > 0:
        if conditional_sweeps is None:
            raise ValueError("num_conditional_sweeps > 0 requires the sweeps to condition on")
        if conditional_sweeps.ndim != 4 or conditional_sweeps.shape[1] < num_conditional_sweeps:
            raise ValueError(
                "conditional_sweeps must have shape [C,T,H,W] with at least "
                f"{num_conditional_sweeps} frames, got {tuple(conditional_sweeps.shape)}"
            )
        target[:, :num_conditional_sweeps] = conditional_sweeps[:, :num_conditional_sweeps].to(
            dtype=target.dtype, device=device
        )  # [3,T_prefix,H,W_model]

    batch: dict[str, object] = {
        "dataset_name": _LIDAR_TRANSFER_DATASET_NAME,
        "system_prompt": _SYSTEM_PROMPT_TRANSFER,
        "lidar": [control, target],
        "num_frames": torch.tensor([num_sweeps], device=device),
        "num_lidar_items_per_sample": [2],
        "control_weights": [[float(control_weight)]],
        "sequence_plan": [
            SequencePlan(
                has_text=True,
                has_vision=False,
                has_lidar=True,
                # The stream is [control, target], so position already says which item is
                # generated; these indexes name the target's clean prefix.
                condition_frame_indexes_lidar=list(range(num_conditional_sweeps)),
            )
        ],
        "fps": torch.tensor([float(lidar_fps)], device=device),
        "conditioning_fps": torch.tensor([float(lidar_fps)], device=device),
        prompt_key: [prompt],
    }
    if negative_prompt:
        batch[f"neg_{prompt_key}"] = [negative_prompt]
    return batch


def validate_lidar_caption_coverage(sample: OmniSampleArgs, num_sweeps: int) -> None:
    """Require a caption file to cover every generated sweep, converted to camera frames."""
    provenance = sample.extra.get("caption_provenance")
    if provenance is None or provenance["mode"] != "caption_file":
        return
    start, end = provenance["frame_range"]
    camera_frames = math.ceil(num_sweeps * _CAMERA_FPS / float(sample.fps))
    validate_caption_coverage("camera_front_wide_120fov", (start, end), (0, camera_frames))


def generate_lidar_sample(sample: OmniSampleArgs, executor: Any, *, seed: int) -> LidarGenerationOutput:
    """Generate sweep chunks in metric units, retaining measured prefixes and source frame IDs."""
    pipeline = getattr(executor, "pipeline", executor)
    assert sample.lidar is not None and sample.lidar.control_path is not None
    assert sample.num_video_frames_per_chunk is not None and sample.num_conditional_frames is not None
    projection = joint_lidar_range_projection(pipeline)
    tcf = joint_lidar_temporal_compression_factor(pipeline)
    control, frame_ids = load_lidar_transfer_control(
        sample.lidar.control_path, max_frames=sample.max_frames, range_projection=projection
    )  # control: [3,T,H,W], frame_ids: [T] or None
    control = conform_lidar_control_width(
        control, range_projection=projection, control_path=str(sample.lidar.control_path)
    )  # [3,T,H,W_model]
    total = control.shape[1]
    validate_lidar_caption_coverage(sample, total)
    geometry = chunk_geometry(total, sample.num_video_frames_per_chunk, sample.num_conditional_frames, tcf)
    condition = joint_lidar_condition(
        sample.lidar,
        num_lidar_sweeps=min(total, geometry.chunk_frames),
        range_projection=projection,
        control_frame_ids=frame_ids,
        published_temporal_compression=tcf,
    )  # [3,T_prefix,H,W_model] or None
    prompt_args = sample.model_copy(
        update={"num_frames": geometry.chunk_frames, "system_prompt": _SYSTEM_PROMPT_TRANSFER}
    )
    key = pipeline.input_caption_key
    prompt_data = get_prompt_sample_data(
        prompt_args,
        pipeline,
        h=control.shape[2],
        w=control.shape[3],
        device=executor.device,
    )
    prompt = prompt_data[key][0]
    if sample.emphasize_control_in_prompt:
        prompt = append_control_emphasis(prompt, [TransferHintKey.LIDAR])
    negative = prompt_data.get(f"neg_{key}", [None])[0]
    options = {
        "guidance": sample.guidance,
        "guidance_interval": sample.guidance_interval,
        "num_steps": sample.num_steps,
        "shift": sample.shift,
        "sigma_max": sample.sigma_max,
        "normalize_cfg": sample.normalize_cfg,
        **distilled_sampling_options(executor),
    }
    previous = None  # [1,3,T_chunk,H,W_model] or None
    chunks = []
    controls = []
    emitted = 0
    for index in range(geometry.num_chunks):
        start = index * geometry.stride
        chunk = pad_temporal_frames(
            control[:, start : min(start + geometry.chunk_frames, total)], geometry.chunk_frames
        )  # [3,T_chunk,H,W_model]
        prefix = (
            condition
            if index == 0
            else previous[0, :, -sample.num_conditional_frames :]
            if sample.num_conditional_frames
            else None
        )  # [3,T_prefix,H,W_model] or None
        count = 0 if prefix is None else prefix.shape[1]
        batch = build_lidar_transfer_batch(
            lidar_control=chunk,
            num_sweeps=geometry.chunk_frames,
            lidar_fps=float(sample.fps),
            num_conditional_sweeps=count,
            conditional_sweeps=prefix,
            prompt_key=key,
            prompt=prompt,
            negative_prompt=negative,
            control_weight=sample.lidar.weight,
            device=executor.device,
        )
        generated = executor.generate_samples_from_batch(
            batch,
            **options,
            seed=[seed + index],
            n_sample=1,
            has_negative_prompt=negative is not None,
            velocity_postprocess_builder=build_control_cfg_postprocess(
                control_guidance=sample.control_guidance,
                control_guidance_interval=(
                    None if sample.control_guidance_interval is None else list(sample.control_guidance_interval)
                ),
            ),
        )
        if not generated.get("lidar"):
            raise RuntimeError("LiDAR transfer generation returned no LiDAR latents")
        latent = generated["lidar"][-1]  # [1,C_l,T_l,H_l,W_l] or [C_l,T_l,H_l,W_l]
        if latent.ndim == 4:
            latent = latent.unsqueeze(0)  # [1,C_l,T_l,H_l,W_l]
        previous = pipeline.decode_lidar(latent).cpu()  # [1,3,T_chunk,H,W_out]
        drop = count if index else 0
        remaining = total - emitted
        output = previous[:, :, drop : drop + remaining]  # [1,3,T_emit,H,W_out]
        chunks.append(output)
        controls.append(chunk[None, :, drop : drop + remaining].cpu())  # [1,3,T_emit,H,W_model]
        emitted += output.shape[2]
    if frame_ids is None:
        # Tensor controls carry no source IDs; follow the existing joint writer's camera-clock convention.
        frame_ids = joint_lidar_sweep_ids(total, camera_fps=_CAMERA_FPS, lidar_fps=float(sample.fps))  # [T]
    return LidarGenerationOutput(
        output_video=torch.cat(chunks, dim=2),  # [1,3,T,H,W_out]
        control_videos={"lidar": torch.cat(controls, dim=2)},  # [1,3,T,H,W_model]
        fps=float(sample.fps),
        original_hw=(control.shape[-2], control.shape[-1]),
        lidar_frame_ids=frame_ids,
    )


def save_lidar_sample(sample: OmniSampleArgs, output: LidarGenerationOutput, pipeline: Any) -> SampleOutputs:
    projection = joint_lidar_range_projection(pipeline)
    files = save_lidar_transfer_outputs(
        output,
        sample.output_dir,
        fps=output.fps,
        video_save_quality=sample.video_save_quality,
        range_projection=projection,
    )
    return SampleOutputs(
        args=sample.model_dump(mode="json"),
        outputs=[
            SampleOutput(
                content={
                    "lidar_file": str(files[0]),
                    "lidar_range_projection": projection.to_dict(),
                    "num_lidar_frames": output.output_video.shape[2],
                },
                files=files,
            )
        ],
    )

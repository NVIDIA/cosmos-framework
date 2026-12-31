# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.inference.pipelines import lidar_transfer


@pytest.mark.L0
@pytest.mark.CPU
def test_each_lidar_chunk_reports_the_sampling_calls_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every chunk's sampling call tells the shared-collective agreement how many calls its request still makes,
    so ranks holding clips with different chunk counts reject the assignment together."""
    sweeps, chunk_sweeps, conditional_sweeps = 9, 5, 1  # strides of 4 sweeps: chunks start at 0 and 4
    control = torch.zeros(3, sweeps, 2, 4)  # [3,T,H,W]
    module = "cosmos_framework.inference.pipelines.lidar_transfer"
    for name, value in {
        "joint_lidar_range_projection": lambda pipeline: None,
        "joint_lidar_temporal_compression_factor": lambda pipeline: 1,
        "load_lidar_transfer_control": lambda *args, **kwargs: (control, None),
        "conform_lidar_control_width": lambda control, **kwargs: control,
        "validate_lidar_caption_coverage": lambda sample, total: None,
        "joint_lidar_condition": lambda *args, **kwargs: None,
        "get_prompt_sample_data": lambda *args, **kwargs: {"caption": ["a road"]},
        "distilled_sampling_options": lambda executor: {},
        "build_lidar_transfer_batch": lambda **kwargs: {},
        "build_control_cfg_postprocess": lambda **kwargs: None,
    }.items():
        monkeypatch.setattr(f"{module}.{name}", value)
    calls: list[int] = []

    def generate_samples_from_batch(batch: dict[str, Any], **kwargs: Any) -> dict[str, list[torch.Tensor]]:
        calls.append(kwargs.get("sampling_calls_remaining", 1))  # the entry default is one call
        return {"lidar": [torch.zeros(1, 1, chunk_sweeps, 2, 4)]}  # [1,C_l,T_l,H_l,W_l]

    pipeline = SimpleNamespace(
        input_caption_key="caption",
        decode_lidar=lambda latent: torch.zeros(1, 3, chunk_sweeps, 2, 4),  # [1,3,T_chunk,H,W]
    )
    executor = SimpleNamespace(
        pipeline=pipeline, device=torch.device("cpu"), generate_samples_from_batch=generate_samples_from_batch
    )
    sample = SimpleNamespace(
        lidar=SimpleNamespace(control_path="sweeps.npz", weight=1.0),
        num_video_frames_per_chunk=chunk_sweeps,
        num_conditional_frames=conditional_sweeps,
        max_frames=None,
        fps=10,
        model_copy=lambda update: None,
        emphasize_control_in_prompt=False,
        guidance=1.0,
        guidance_interval=None,
        num_steps=1,
        shift=1.0,
        sigma_max=80.0,
        normalize_cfg=False,
        control_guidance=1.0,
        control_guidance_interval=None,
    )

    output = lidar_transfer.generate_lidar_sample(sample, executor, seed=0)  # type: ignore[arg-type]

    assert calls == [2, 1]
    assert output.output_video.shape[2] == sweeps

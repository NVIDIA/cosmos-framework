# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Camera layouts for supplied Action benchmark batches."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from cosmos_framework.inference.inferencer import Inferencer
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleOverrides
from cosmos_framework.inference.runner_test import RecordingPipeline, _snapshot

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("mode", "views"),
    [
        (ModelMode.POLICY, 2),
        (ModelMode.INVERSE_DYNAMICS, 2),
        (ModelMode.WAM, 2),
        (ModelMode.FORWARD_DYNAMICS, 1),
    ],
)
def test_camera_action_batch_decodes_views_separately_and_policy_saves_only_actions(
    tmp_path: Path, mode: ModelMode, views: int
) -> None:
    from safetensors.torch import load_file

    from cosmos_framework.data.sequence_packing import SequencePlan

    horizon = 4
    frames = 1 if mode == ModelMode.POLICY else horizon + 1
    snapshot = _snapshot(tmp_path)
    snapshot.config["model"]["config"]["tokenizer"]["spatial_compression_factor"] = 8
    executor = RecordingPipeline(snapshot)
    decoded_shapes: list[tuple[int, ...]] = []

    def decode(latent: torch.Tensor) -> torch.Tensor:
        decoded_shapes.append(tuple(latent.shape))
        # View 0 is black, view 1 is white in the decoder's [-1,1] convention.
        return latent[:, :3, :1].expand(1, 3, frames, 232, 264)

    executor.pipeline = SimpleNamespace(
        input_caption_key="ai_caption",
        input_video_key="video",
        input_image_key="images",
        config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
        decode=decode,
    )
    action = torch.arange(horizon * 9, dtype=torch.float32).reshape(horizon, 9)
    latent = torch.cat([torch.full((1, 3, 2, 1, 1), level) for level in (-1.0, 1.0)[:views]], dim=2)
    executor.generate_samples_from_batch = lambda _data, **_kwargs: {"vision": [latent], "action": [action]}
    owner = Inferencer.from_executor(cast(Any, executor))
    target = tmp_path / mode.value
    sample = OmniSampleOverrides(
        name="camera",
        output_dir=target,
        num_frames=horizon + 1,
        prompt="metadata",
        seed=7,
        prompt_upsampling=False,
    ).build_sample(model_config=owner.settings)
    sample = sample.model_copy(update={"model_mode": mode, "condition_frame_indexes_vision": [0]})
    data = {
        "ai_caption": [["left", "right"][:views]],
        "video": torch.zeros(1, 3, views * frames, 256, 320, dtype=torch.uint8),
        "image_size": torch.tensor([[256, 320, 239, 271]]),
        "sample_n_views": torch.tensor([views]),
        "num_video_frames_per_view": torch.tensor([frames]),
        "enable_per_camera_vae_encoding": True,
        "sequence_plan": [
            SequencePlan(has_text=True, has_vision=True, has_action=True, condition_frame_indexes_vision=[0])
        ],
    }
    if views == 1:
        for key in ("sample_n_views", "num_video_frames_per_view", "enable_per_camera_vae_encoding"):
            del data[key]
        data["ai_caption"] = ["left"]
    elif mode == ModelMode.WAM:
        mixed = {**data, "image_size": torch.tensor([[[256, 320, 239, 271], [256, 320, 220, 271]]])}
        with pytest.raises(ValueError, match="same image_size"):
            owner.generate_prepared_batch([sample], mixed, save_outputs=False)
    results = owner.generate_prepared_batch([sample], data, save_outputs=True)
    assert results[0].status == "success"
    if mode == ModelMode.POLICY:
        assert decoded_shapes == []
        assert not list(target.glob("*.mp4"))
        torch.testing.assert_close(load_file(target / "output.safetensors")["action"], action)
    else:
        assert decoded_shapes == [(1, 3, 2, 1, 1)] * views
        assert (target / "vision.mp4").is_file()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Policy entry contracts: observed RGB only, independent actions, shared evaluation cohorts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import Dataset

from cosmos_framework.evaluation.inference_eval.metrics_glue import compute_sample_metrics
from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.preprocessing.action import (
    build_action_batch,
    validate_policy_observations,
)
from cosmos_framework.inference.preprocessing.dataset_requests import DatasetArgs, _select_dataloader
from cosmos_framework.inference.preprocessing.dataset_samples import (
    MapDatasetSamples,
    _collate_sample,
    _normalize_caption,
)
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleOverrides
from cosmos_framework.inference.runner_action_test import _snapshot
from cosmos_framework.inference.runner_test import RecordingPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class PolicyExecutor(RecordingPipeline):
    input_video_key = "video"
    input_caption_key = "ai_caption"
    input_image_key = "images"

    def generate_samples_from_batch(self, data: dict[str, Any], **kwargs: Any) -> dict[str, list[torch.Tensor]]:
        self.calls.append({"data": data, **kwargs})
        steps = data["action"][0][0].shape[0]
        return {"vision": [torch.zeros(1, 16, 1, 1, 1)], "action": [torch.ones(steps, 10)]}  # action: [T,10]

    def generate(self, prompts: Sequence[str], **kwargs: Any) -> list[torch.Tensor]:
        raise AssertionError("Policy requires raw batch execution")

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        raise AssertionError("Policy must never decode its observed RGB")


def _batch(steps: int = 16) -> dict[str, Any]:
    return build_action_batch(
        video=torch.zeros(3, steps + 1, 32, 32, dtype=torch.uint8),  # [3,T+1,H,W]
        action=torch.zeros(steps, 64),  # [T,64]
        raw_action_dim=10,
        prompt="Pick up the cup",
        view_point="ego_view",
        domain_name="bridge_orig_lerobot",
        model_mode=ModelMode.POLICY,
        action_chunk_size=steps,
        fps=24,
        resolution="256",
        input_video_key="video",
        device="cpu",
    )


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("steps", [1, 16])
def test_policy_entry_preserves_action_horizon_through_saving_and_scoring(
    tmp_path: Path, prepared: bool, steps: int
) -> None:
    executor = PolicyExecutor(_snapshot(tmp_path))
    if prepared:
        owner = inferencer.Inferencer.from_executor(executor)
        sample = OmniSampleOverrides(
            name="policy",
            model_mode=ModelMode.POLICY,
            prompt="Pick up the cup",
            num_frames=steps + 1,
            output_dir=tmp_path / "out",
        ).build_sample(model_config=owner.settings)
        (result,) = owner.generate_prepared_batch([sample], _batch(steps))
    else:
        image = tmp_path / "first.png"
        Image.new("RGB", (32, 32), (100, 120, 80)).save(image)
        path = tmp_path / "request.json"
        path.write_text(
            json.dumps(
                {
                    "name": "policy",
                    "model_mode": "policy",
                    "vision_path": str(image),
                    "domain_name": "bridge_orig_lerobot",
                    "prompt": "Pick up the cup",
                    "num_frames": steps + 1,
                }
            )
        )
        (result,) = runner.run_inference([path], tmp_path / "out", pipeline=executor)
    assert result.status == "success"
    (call,) = executor.calls
    assert call["num_steps"] == 10
    data = call["data"]
    assert data["video"][0][0].shape[1] == 1
    assert data["action"][0][0].shape[0] == steps
    assert data["sequence_plan"][0].condition_frame_indexes_vision == [0]
    assert data["sequence_plan"][0].condition_frame_indexes_action == []
    assert torch.tensor(result.outputs[0].content["action"]).shape == (steps, 10)
    files = result.outputs[0].files
    assert not any(p.suffix in (".mp4", ".png", ".jpg") for p in files)
    tensor_file = next(p for p in files if p.suffix == ".safetensors")
    assert set(load_file(tensor_file)) == {"action"}

    assert load_file(tensor_file)["action"].shape == (steps, 10)
    metrics = compute_sample_metrics(
        "cohort/policy/sample", None, (torch.zeros(steps, 10), None), result, tmp_path / "out", ".mp4"
    )
    assert metrics["action_mse"] == pytest.approx(1.0)


@pytest.mark.parametrize("views", [1, 2, 3])
def test_policy_observations_require_exactly_one_image_in_each_camera(views: int) -> None:
    data = _batch()
    data["video"] = [[torch.zeros(3, views, 32, 32)]]
    data["sample_n_views"] = torch.tensor([views])
    data["num_video_frames_per_view"] = torch.tensor([1])
    validate_policy_observations(data, video_key="video", batch_size=1)
    data["video"] = [[torch.zeros(3, views * 17, 32, 32)]]
    with pytest.raises(ValueError, match="one observed RGB frame per camera"):
        validate_policy_observations(data, video_key="video", batch_size=1)


def test_policy_per_camera_captions_keep_their_batch_and_camera_axes() -> None:
    raw = {"ai_caption": ["left", {"task": "right"}]}
    assert json.loads(_normalize_caption(raw)) == ["left", json.dumps({"task": "right"})]
    assert _collate_sample(raw)["ai_caption"] == [raw["ai_caption"]]


class Windows(Dataset):
    mode = "policy"

    def __len__(self) -> int:
        return 1000

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"ai_caption": str(index)}


def test_historical_250_quota_uses_the_same_source_windows_in_mode_order() -> None:
    selected = list(range(0, 168, 2))
    samples = MapDatasetSamples(
        Windows(),
        ["policy", "inverse_dynamics", "wam"],
        selected,
        None,
        "256",
        "cohort",
        mode_sample_limits={"policy": 84, "inverse_dynamics": 84, "wam": 82},
        sample_overrides_data={"num_steps": 30},
    )
    assert len(samples) == 250
    ids: dict[str, list[int]] = {mode: [] for mode in ("policy", "inverse_dynamics", "wam")}
    modes = []
    for sample, _ in samples:
        mode = sample.model_mode.value
        assert sample.prompt is not None
        ids[mode].append(int(sample.prompt))
        modes.append(mode)
        assert sample.num_steps == (10 if mode == "policy" else 30)
    assert ids == {"policy": selected, "inverse_dynamics": selected, "wam": selected[:82]}
    assert modes == ["policy"] * 84 + ["inverse_dynamics"] * 84 + ["wam"] * 82
    assert DatasetArgs(model_mode="policy_id_wam", num_samples=84).num_samples == 84


def test_nested_training_loader_selector_preserves_the_requested_action_cohort() -> None:
    loaders = {
        "action": {
            "dataloader": {
                "dataloaders": {
                    "camera": {"dataloader": {"dataset": {"list_of_datasets": [{"name": "gear"}, {"name": "yam"}]}}}
                }
            }
        }
    }
    key, _, dataset, _ = _select_dataloader(loaders, "yam")
    assert key == "action/camera"
    assert dataset["list_of_datasets"] == [{"name": "yam"}]


def test_policy_rejects_a_prepared_batch_with_future_rgb_before_sampling(tmp_path: Path) -> None:
    executor = PolicyExecutor(_snapshot(tmp_path))
    owner = inferencer.Inferencer.from_executor(executor)
    sample = OmniSampleOverrides(
        name="policy", model_mode=ModelMode.POLICY, prompt="Pick up the cup", num_frames=17, output_dir=tmp_path / "out"
    ).build_sample(model_config=owner.settings)
    data = _batch()
    data["video"] = [[torch.zeros(3, 17, 32, 32, dtype=torch.uint8)]]
    with pytest.raises(ValueError, match="one observed RGB frame per camera"):
        owner.generate_prepared_batch([sample], data)
    assert not executor.calls

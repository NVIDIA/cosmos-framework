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

"""The actual MoT loss entry consumes masks and leaves LiDAR supervision unchanged."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.trainer.pipelines.mot.batch_transport import (
    broadcast_prepared_batch,
    prepare_batch_transport,
)
from cosmos_framework.trainer.pipelines.mot.caption_auxiliary import build_roi_loss_components
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class UnitFlow:
    def train_time_weight(self, time: torch.Tensor, kwargs: dict[str, Any]) -> torch.Tensor:  # [B,T] -> [B,T]
        return torch.ones_like(time, **kwargs)  # [B,T]


@pytest.mark.parametrize("roi_enabled", [False, True])
def test_executor_applies_rgb_weights_without_reweighting_lidar(roi_enabled: bool) -> None:
    weights = torch.zeros(2, 1, 1, 2)  # [G,T,H,W]
    weights[1, 0, 0, 0], weights[0, 0, 0, 1] = 4, 0.25  # [], []
    if roi_enabled:
        roi = torch.tensor([[[False, True]]])  # [T,H,W]
        weights = build_roi_loss_components(roi, weights, target_share=0.2, max_multiplier=32)  # [G,T,H,W]
    clean = GenerationDataClean(batch_size=1, is_image_batch=False, vision_spatial_components=[weights])
    payload = MoTPipelineExecutor._pack_training_payload([], [], clean, {}, None, [])
    restored = MoTPipelineExecutor._unpack_training_payload(payload)[2]
    torch.testing.assert_close(restored.vision_spatial_components[0], weights)
    config = SimpleNamespace(
        spatial_loss=SpatialLossConfig(("base", "detail"), {"base": 0.25, "detail": 4.0}, {"detail": 0}),
        causal_training_strategy="none",
        vision_gen=True,
        lidar_state_ch=128,
        radar_state_ch=None,
        action_gen=False,
        sound_gen=False,
        rectified_flow_training_config=SimpleNamespace(
            normalize_loss_by_active=False,
            exclude_fully_conditioned_items=False,
            image_loss_scale=None,
            loss_scale=1.0,
            lidar_loss_scale=2.0,
            loss_reduction_mode="local_item_mean",
        ),
    )
    model = SimpleNamespace(
        config=config,
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
        rectified_flow_image=UnitFlow(),
        rectified_flow_video=UnitFlow(),
        _get_load_balancing_loss_meshes=lambda: (None, None),
        _loss_averaging_group=lambda: (None, 1),
        _record_optimizer_window_modality_activity=lambda *_: None,
    )
    model.pipeline = model
    vision = torch.tensor([[[[2.0, 3.0]]]], requires_grad=True)  # [C,T,H,W]
    lidar = torch.full((1, 1, 1, 1), 4.0, requires_grad=True)  # [C,T,H,W]
    stream = SimpleNamespace(
        condition_mask=[torch.zeros(1, 1, 1)], tokens=torch.zeros(1), mse_loss_indexes=torch.arange(1)
    )
    packed = SimpleNamespace(vision=stream, lidar=stream, action=None, sound=None)
    noised = SimpleNamespace(
        vt_target_vision=[torch.zeros_like(vision)],
        vt_target_lidar=[torch.zeros_like(lidar)],
        vision_spatial_components=restored.vision_spatial_components,
    )
    loss, metrics = MoTPipelineExecutor._compute_losses(
        model,
        {"preds_vision": [vision], "preds_lidar": [lidar]},
        packed,
        noised,
        torch.ones(1, 1),
        False,
        timesteps_lidar=torch.ones(1, 1),
        unweighted_vision_metrics=roi_enabled,
    )  # [], dict[str,Tensor]
    loss.backward()
    expected_rgb = 5.0 if roi_enabled else (4 * 4 + 9 * 0.25) / 4.25
    torch.testing.assert_close(loss, torch.tensor(expected_rgb + 2 * 16))
    torch.testing.assert_close(lidar.grad, torch.full_like(lidar, 16))
    assert "spatial_loss_share/detail" in metrics
    torch.testing.assert_close(metrics["flow_matching_loss_vision_uniform"], torch.tensor(6.5))
    noised.vision_spatial_components = None
    with pytest.raises(ValueError, match="spatial components are missing"):
        MoTPipelineExecutor._compute_losses(
            model, {"preds_vision": [vision], "preds_lidar": [lidar]}, packed, noised, torch.ones(1, 1), False
        )

    # Hybrid editing/short-radar batches explicitly keep the uniform objective.
    config.spatial_loss.allow_unweighted_batches = True
    compute_losses: Any = MoTPipelineExecutor._compute_losses
    uniform, uniform_metrics = compute_losses(
        model,
        {"preds_vision": [vision], "preds_lidar": [lidar]},
        packed,
        noised,
        torch.ones(1, 1),
        False,
        timesteps_lidar=torch.ones(1, 1),
    )  # [], dict[str,Tensor]
    torch.testing.assert_close(uniform, torch.tensor(6.5 + 2 * 16))
    assert not any(name.startswith("spatial_loss_") for name in uniform_metrics)

    if roi_enabled:
        # A caption-only batch in the same hybrid job has one ROI component and no WSM class shares.
        roi_mask = torch.tensor([[[False, True]]])  # [T,H,W]
        weights = build_roi_loss_components(roi_mask, None, target_share=0.8, max_multiplier=32)  # [1,T,H,W]
        noised.vision_spatial_components = [weights]
        roi_loss, roi_metrics = compute_losses(
            model,
            {"preds_vision": [vision], "preds_lidar": [lidar]},
            packed,
            noised,
            torch.ones(1, 1),
            False,
            timesteps_lidar=torch.ones(1, 1),
            unweighted_vision_metrics=True,
            roi_only_components=True,
        )  # [], dict[str,Tensor]
        torch.testing.assert_close(roi_loss, torch.tensor(0.2 * 4 + 0.8 * 9 + 2 * 16))
        assert not any(name.startswith("spatial_loss_") for name in roi_metrics)


def test_cp_transport_preserves_mixed_spatial_payload(tmp_path: Path) -> None:
    weights = torch.ones(6, 4, 8, 8)  # [G,V*LT,H,W], exceeds the small-tensor header threshold
    clean = GenerationDataClean(batch_size=2, is_image_batch=False, vision_spatial_components=[None, weights, None])
    payload = MoTPipelineExecutor._pack_training_payload([], [], clean, {}, None, [])
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        assert dist.group.WORLD is not None
        received = broadcast_prepared_batch(prepare_batch_transport(payload), dist.group.WORLD, 0)
        restored = MoTPipelineExecutor._unpack_training_payload(received)[2].vision_spatial_components
        assert restored is not None and restored[0] is None and restored[2] is None
        torch.testing.assert_close(restored[1], weights)
    finally:
        dist.destroy_process_group()

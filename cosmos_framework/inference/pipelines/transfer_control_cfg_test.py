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


from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan, pack_input_sequence
from cosmos_framework.inference.pipelines.transfer import (
    _build_no_control_inference_state,
    _gather_flat_ranges,
    _scatter_mix_flat_ranges,
    build_control_cfg_postprocess,
)
from cosmos_framework.inference.sampling.velocity_postprocess import VelocityPostprocess


@pytest.fixture(autouse=True)
def _supported_causal_transfer_pyav(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Transfer tests independent of the PyAV installed by the test host."""
    from cosmos_framework.inference.pipelines import transfer

    monkeypatch.setattr(transfer.av, "__version__", "18.0.0")


@pytest.mark.L0
def test_no_control_state_preserves_multiview_target_metadata() -> None:
    control_tokens = torch.zeros(2, 3)  # [N_control,D]
    target_tokens = torch.ones(4, 3)  # [N_target,D]
    control_positions = torch.arange(2)  # [T_control]
    target_positions = torch.arange(4)  # [T_target]
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[control_tokens, target_tokens],
        temporal_positions_vision=[control_positions, target_positions],
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[7, 7],
        vision_view_ids=[torch.tensor([0, 2, 4, 5, 7, 8, 10])] * 2,  # per-item [V]
    )
    plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[],
            condition_view_indexes_vision=[1],
            share_vision_temporal_positions=True,
        )
    ]

    result = _build_no_control_inference_state(plans, data)

    assert result is not None
    plans_no_control, data_no_control, target_ranges = result
    assert target_ranges == [[(control_tokens.numel(), control_tokens.numel() + target_tokens.numel())]]
    assert data_no_control.x0_tokens_vision is not None
    assert data_no_control.x0_tokens_vision[0] is target_tokens
    assert data_no_control.temporal_positions_vision is not None
    assert data_no_control.temporal_positions_vision[0] is target_positions
    assert data_no_control.num_vision_items_per_sample is None
    assert data_no_control.num_views_per_vision_item == [7]
    assert data_no_control.vision_view_ids is not None
    assert data_no_control.vision_view_ids[0].tolist() == [0, 2, 4, 5, 7, 8, 10]
    assert plans_no_control[0].condition_view_indexes_vision == [1]
    assert plans_no_control[0].share_vision_temporal_positions is False
    assert plans_no_control[0].has_lidar is False


@pytest.mark.L0
def test_no_control_state_repacking_keeps_known_camera_tokens_clean() -> None:
    control_tokens = torch.zeros((1, 1, 6, 1, 1), dtype=torch.float32)  # [B,C,V*T,H,W]
    target_tokens = torch.ones((1, 1, 6, 1, 1), dtype=torch.float32)  # [B,C,V*T,H,W]
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[control_tokens, target_tokens],
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
    )
    plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_view_indexes_vision=[1],
            share_vision_temporal_positions=True,
        )
    ]

    result = _build_no_control_inference_state(plans, data)

    assert result is not None
    plans_no_control, data_no_control, _ = result
    packed = pack_input_sequence(
        sequence_plans=plans_no_control,
        input_text_indexes=[[10]],
        gen_data_clean=data_no_control,
        input_timesteps=torch.tensor([0.25], dtype=torch.float32),  # [B]
        special_tokens={
            "eos_token_id": 151645,
            "start_of_generation": 151652,
            "end_of_generation": 151653,
        },
        temporal_compression_factor=1,
    )

    assert packed.vision is not None
    expected_condition_mask = torch.tensor(
        [[[0.0]], [[0.0]], [[1.0]], [[1.0]], [[0.0]], [[0.0]]],
        dtype=torch.float32,
    )  # [T,1,1]
    assert torch.equal(packed.vision.condition_mask[0], expected_condition_mask)


@pytest.mark.L0
def test_no_control_state_keeps_lidar_target_like_camera_views() -> None:
    cam_control = torch.zeros(2, 3)
    cam_target = torch.ones(4, 3)
    lidar_control = torch.full((3, 3), 2.0)
    lidar_target = torch.full((5, 3), 3.0)
    lidar_control_raw = torch.zeros(1)
    lidar_target_raw = torch.ones(1)
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[cam_control, cam_target],
        num_vision_items_per_sample=[2],
        x0_tokens_lidar=[lidar_control, lidar_target],
        raw_state_lidar=[lidar_control_raw, lidar_target_raw],
        num_lidar_items_per_sample=[2],
        fps_lidar=torch.tensor([10.0]),
    )
    plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=True,
            condition_frame_indexes_vision=[],
            condition_frame_indexes_lidar=[],
            vision_temporal_position_groups=[0, 0],
        )
    ]

    result = _build_no_control_inference_state(plans, data)

    assert result is not None
    plans_no_control, data_no_control, target_ranges = result
    cam_control_n = cam_control.numel()
    cam_target_n = cam_target.numel()
    lidar_control_n = lidar_control.numel()
    lidar_target_n = lidar_target.numel()
    cam_target_end = cam_control_n + cam_target_n
    lidar_target_start = cam_target_end + lidar_control_n
    # Packed [cam_ctrl | cam_tgt | lidar_ctrl | lidar_tgt]; keep last item of each stream.
    assert target_ranges == [
        [(cam_control_n, cam_target_end), (lidar_target_start, lidar_target_start + lidar_target_n)]
    ]
    assert data_no_control.x0_tokens_vision is not None
    assert data_no_control.x0_tokens_vision[0] is cam_target
    assert data_no_control.x0_tokens_lidar is not None
    assert data_no_control.x0_tokens_lidar[0] is lidar_target
    assert data_no_control.raw_state_lidar is not None
    assert data_no_control.raw_state_lidar[0] is lidar_target_raw
    assert data_no_control.num_lidar_items_per_sample is None
    assert data_no_control.fps_lidar is not None
    assert float(data_no_control.fps_lidar[0]) == 10.0
    assert plans_no_control[0].has_lidar is True
    assert plans_no_control[0].condition_frame_indexes_lidar == []

    full = torch.arange(cam_control_n + cam_target_n + lidar_control_n + lidar_target_n, dtype=torch.float32)
    gathered = _gather_flat_ranges(full, target_ranges[0])
    assert gathered.numel() == cam_target_n + lidar_target_n
    mixed = _scatter_mix_flat_ranges(full, torch.zeros_like(gathered), target_ranges[0], control_guidance=2.0)
    assert mixed[:cam_control_n].equal(full[:cam_control_n])
    lidar_ctrl_start = cam_control_n + cam_target_n
    assert mixed[lidar_ctrl_start : lidar_ctrl_start + lidar_control_n].equal(
        full[lidar_ctrl_start : lidar_ctrl_start + lidar_control_n]
    )
    assert mixed[cam_control_n:lidar_ctrl_start].equal(full[cam_control_n:lidar_ctrl_start] * 2)
    assert mixed[lidar_ctrl_start + lidar_control_n :].equal(full[lidar_ctrl_start + lidar_control_n :] * 2)


@pytest.mark.L0
def test_control_cfg_increment_is_independent_of_text_guidance() -> None:
    control_tokens = torch.zeros(2, 3)  # [N_control,D]
    target_tokens = torch.ones(4, 3)  # [N_target,D]
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[control_tokens, target_tokens],
        num_vision_items_per_sample=[2],
    )
    plans = [SequencePlan(has_text=True, has_vision=True)]

    control_width = control_tokens.numel()
    target_width = target_tokens.numel()
    packed_width = control_width + target_width
    full = torch.arange(packed_width, dtype=torch.float32) + 10.0  # [N]
    no_control = torch.arange(target_width, dtype=torch.float32) + 1.0  # [N_target]
    unconditional = torch.full((packed_width,), -2.0)  # [N]
    noise = torch.zeros_like(full)  # [N]
    timestep = torch.tensor([0.5])  # [B]
    model = SimpleNamespace(_get_velocity=Mock(return_value=[no_control]))

    control_guidance = 2.0
    text_guidance = 3.0
    builder = build_control_cfg_postprocess(control_guidance=control_guidance)
    assert builder is not None
    postprocess = builder(
        model=model,
        cond_tokens=[[7]],
        sequence_plans=plans,
        gen_data_clean=data,
    )
    assert postprocess is not None

    adjusted_conditional = postprocess([full], [noise], timestep, text_guidance)[0]  # [N]
    actual = unconditional + text_guidance * (adjusted_conditional - unconditional)  # [N]
    expected = unconditional + text_guidance * (full - unconditional)  # [N]
    expected[control_width:] += (control_guidance - 1.0) * (full[control_width:] - no_control)  # [N_target]
    torch.testing.assert_close(actual, expected)

    with pytest.raises(ValueError, match="text guidance scale 0.0"):
        postprocess([full], [noise], timestep, 0.0)


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.parametrize("cache_enabled", [False, True])
@pytest.mark.parametrize("interval", [None, [0.25, 0.75]])
def test_control_cfg_declares_actual_cfg_branches(cache_enabled: bool, interval: list[float] | None) -> None:
    """The sampler must see the actual branch count even when caching is disabled."""
    control = torch.zeros(2, 3)  # [N_control,D]
    target = torch.ones(4, 3)  # [N_target,D]
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[control, target],
        num_vision_items_per_sample=[2],
    )
    no_control = torch.zeros(target.numel())  # [D_target]
    model = SimpleNamespace(_get_velocity=Mock(return_value=[no_control]))
    if cache_enabled:
        model._diffusion_cache = Mock()
    builder = build_control_cfg_postprocess(control_guidance=2.0, control_guidance_interval=interval)
    assert builder is not None
    postprocess = builder(
        model=model,
        cond_tokens=[[7]],
        sequence_plans=[SequencePlan(has_text=True, has_vision=True)],
        gen_data_clean=data,
    )
    assert isinstance(postprocess, VelocityPostprocess)
    noise = torch.zeros(control.numel() + target.numel())  # [D_full]
    full_velocity = torch.ones_like(noise)  # [D_full]
    for value in (0.9, 0.75, 0.5, 0.25, 0.1):
        timestep = torch.tensor([[value]])  # [B,1]
        before = model._get_velocity.call_count
        pathways = postprocess.cfg_branches(timestep)
        planned_forwards = len(pathways)
        assert model._get_velocity.call_count == before
        postprocess([full_velocity], [noise], timestep, 1.0)
        assert model._get_velocity.call_count - before == planned_forwards
        active = interval is None or 0.25 < value < 0.75
        assert pathways == (("cond_no_control",) if active else ())
        assert planned_forwards == int(active)
    if cache_enabled:
        assert model._diffusion_cache.mock_calls == []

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

import pytest
import torch

from cosmos_framework.data.sequence_packing.common.sequence import PackedSequenceBuilder, SequencePlan


@pytest.mark.L0
def test_sequence_plan_serializes_condition_view_indexes() -> None:
    plan = SequencePlan(has_text=True, has_vision=True, condition_view_indexes_vision=[0, 2])

    assert plan.as_dict()["condition_view_indexes_vision"] == [0, 2]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("fps", "seconds_per_frame", "known"), [(30.0, 4 / 30.0, True), (None, 1.0, False)])
def test_pack_vision_tokens_records_whether_the_frame_rate_was_known(
    fps: float | None, seconds_per_frame: float, known: bool
) -> None:
    builder = PackedSequenceBuilder()
    builder.begin_sample(0)
    builder.pack_vision_tokens(
        torch.zeros(1, 4, 2, 4, 4),  # [1,C,T,H,W]
        condition_frame_indexes_vision=[0],
        input_timestep=0.5,
        latent_patch_size=2,
        vision_fps=fps,
        enable_fps_modulation=False,
        base_fps=24.0,
        temporal_compression_factor=4,
        vision_temporal_positions=None,
        temporal_position_period=None,
    )

    assert builder.vision is not None
    assert builder.vision.seconds_per_frame == pytest.approx([seconds_per_frame])
    assert builder.vision.seconds_per_frame_known == [known]

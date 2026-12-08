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

"""Run the pipeline's packing boundary against the real merged data implementation."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan, pack_input_sequence
from cosmos_framework.trainer.pipelines.mot.pipeline_scope_test import MOT_DIR, _source_class

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("view_ids", [None, [0, 1]])
def test_pipeline_packs_with_the_merged_schema(view_ids: list[int] | None) -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"pack_input_sequence"})
    cls.pack_input_sequence.__globals__["pack_input_sequence"] = pack_input_sequence
    pipeline = cls()
    pipeline.tokenizer_vision_gen = SimpleNamespace(temporal_compression_factor=4)
    pipeline.tokenizer_lidar_gen = None
    pipeline.tokenizer_radar_gen = None
    pipeline.llm_special_tokens = {"eos_token_id": 2, "start_of_generation": 3, "end_of_generation": 4}
    # The removed cross-view alignment option is deliberately absent, as on the
    # source revision consumed by RF-020's canonical packer.
    pipeline.config = SimpleNamespace(
        diffusion_expert_config=SimpleNamespace(
            patch_spatial=1,
            unified_3d_mrope_reset_spatial_ids=True,
            unified_3d_mrope_temporal_modality_margin=0,
            enable_fps_modulation=False,
            base_fps=24,
            sound_base_temporal_compression_factor=None,
            vision_temporal_position_mode="latent_index",
            # Read by the T packing boundary for the LiDAR and radar streams this batch lacks.
            lidar_patch_spatial_hw=None,
            radar_patch_spatial_hw=None,
        ),
        # The T boundary validates cross-view FPS only on the multiview pathway.
        joint_attn_implementation="two_way",
        video_temporal_causal=False,
        max_action_dim=32,
    )
    captions = [[10, 11]] if view_ids is None else [[10, 11], [12]]
    rng = torch.get_rng_state().clone()
    packed = pipeline.pack_input_sequence(
        [SequencePlan(has_text=True, text_view_ids=view_ids)],
        captions,
        GenerationDataClean(batch_size=1, is_image_batch=True),
        torch.tensor([0.5]),
    )
    assert isinstance(packed, PackedSequence)
    expected_ids = [10, 11, 2] if view_ids is None else [10, 11, 2, 12, 2]
    assert packed.text_ids.tolist() == expected_ids
    assert packed.sequence_length == len(expected_ids)
    assert torch.equal(torch.get_rng_state(), rng)
    if view_ids is not None:
        assert packed.text_caption_view_ids == [view_ids]
        assert packed.text_caption_lens == [[3, 2]]

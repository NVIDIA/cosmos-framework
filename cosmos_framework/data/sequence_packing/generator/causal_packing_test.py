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

"""Unit tests for condition_mask in causal training packing.

Covers:
  A. Vision condition_mask shape and values for various k
  B. Timestep handling (float vs scalar tensor)
  C. Action tokens are always conditioning in TC packing
"""

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import (
    SequencePlan,
    pack_input_sequence,
)

_SPECIAL_TOKENS = {"eos_token_id": 0, "start_of_generation": 1, "end_of_generation": 2}


def _make_vision_gen_data(batch_size: int = 1, num_frames: int = 5, h: int = 4, w: int = 4):
    x0_tokens_vision = [torch.randn(1, 16, num_frames, h, w, dtype=torch.bfloat16) for _ in range(batch_size)]
    return GenerationDataClean(
        batch_size=batch_size,
        is_image_batch=False,
        x0_tokens_vision=x0_tokens_vision,
        x0_tokens_action=None,
    )


@pytest.mark.L0
def test_temporal_causal_spans_track_payload_slices() -> None:
    """Temporal-causal packing couples each interleaved span to its payload slice."""
    num_frames = 3
    tcf = 2
    action_dim = 32
    patch_h = 2
    patch_w = 2
    patches_per_frame = patch_h * patch_w
    x0_tokens_vision = [torch.randn(1, 16, num_frames, patch_h, patch_w, dtype=torch.bfloat16)]
    x0_tokens_action = [torch.randn(1, (num_frames - 1) * tcf, action_dim, dtype=torch.bfloat16)]
    gen_data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=x0_tokens_vision,
        x0_tokens_action=x0_tokens_action,
    )
    plan = SequencePlan(
        has_text=False,
        has_vision=True,
        has_action=True,
        condition_frame_indexes_vision=[0],
    )

    packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]), tcf=tcf, action_dim=action_dim)

    assert packed.vision is not None
    assert packed.action is not None
    # Model-facing payload storage remains grouped for current downstream code,
    # while each span records the logical payload slice it represents.
    assert len(packed.vision.tokens) == 1
    assert len(packed.vision.token_shapes) == 1
    assert len(packed.action.tokens) == 1
    assert len(packed.action.token_shapes) == 1
    assert len(packed.vision.spans) == num_frames
    assert len(packed.action.spans) == num_frames

    expected_action_indexes: list[int] = []
    expected_vision_indexes: list[int] = []
    expected_action_sequence_starts: list[int] = []
    expected_vision_sequence_starts: list[int] = []
    cursor = 0
    for _ in range(num_frames):
        expected_action_sequence_starts.append(cursor)
        expected_action_indexes.extend(range(cursor, cursor + tcf))
        cursor += tcf
        expected_vision_sequence_starts.append(cursor)
        expected_vision_indexes.extend(range(cursor, cursor + patches_per_frame))
        cursor += patches_per_frame

    assert torch.equal(packed.action.sequence_indexes, torch.tensor(expected_action_indexes))
    assert torch.equal(packed.vision.sequence_indexes, torch.tensor(expected_vision_indexes))

    assert [span.sequence_start for span in packed.action.spans] == expected_action_sequence_starts
    assert [span.sequence_len for span in packed.action.spans] == [tcf] * num_frames
    assert [span.payload_index for span in packed.action.spans] == [0] * num_frames
    assert [span.payload_start for span in packed.action.spans] == [frame_t * tcf for frame_t in range(num_frames)]
    assert [span.payload_len for span in packed.action.spans] == [tcf] * num_frames
    assert [span.payload_shape for span in packed.action.spans] == [(tcf,)] * num_frames

    assert [span.sequence_start for span in packed.vision.spans] == expected_vision_sequence_starts
    assert [span.sequence_len for span in packed.vision.spans] == [patches_per_frame] * num_frames
    assert [span.payload_index for span in packed.vision.spans] == [0] * num_frames
    assert [span.payload_start for span in packed.vision.spans] == [
        frame_t * patches_per_frame for frame_t in range(num_frames)
    ]
    assert [span.payload_len for span in packed.vision.spans] == [patches_per_frame] * num_frames
    assert [span.payload_shape for span in packed.vision.spans] == [(1, patch_h, patch_w)] * num_frames


def _pack_tc(gen_data, sequence_plans, input_timesteps, tcf: int = 4, action_dim: int = 32):
    """Helper: pack with video_temporal_causal=True, unified_3d_mrope."""
    return pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[] for _ in range(len(sequence_plans))],
        gen_data_clean=gen_data,
        input_timesteps=input_timesteps,
        special_tokens=_SPECIAL_TOKENS,
        video_temporal_causal=True,
        temporal_compression_factor=tcf,
        skip_text_tokens=True,
        action_dim=action_dim,
    )


# =============================================================================
# A. Vision condition_mask shape and values
# =============================================================================


class TestVisionConditionMask:
    @pytest.mark.L0
    def test_k0_all_supervised(self):
        """k=0: all vision frames have condition_mask=0."""
        gen_data = _make_vision_gen_data(num_frames=5)
        plan = SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[])
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]))
        mask = packed.vision.condition_mask[0]
        assert mask.shape[0] == 5
        assert torch.all(mask == 0.0), "All frames should be supervised (mask=0)"

    @pytest.mark.L0
    def test_k1_first_frame_clean(self):
        """k=1: frame 0 conditioning (mask=1), frames 1..4 supervised (mask=0)."""
        gen_data = _make_vision_gen_data(num_frames=5)
        plan = SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[0])
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]))
        mask = packed.vision.condition_mask[0]
        assert mask[0, 0, 0] == 1.0, "Frame 0 should be conditioning"
        for t in range(1, 5):
            assert mask[t, 0, 0] == 0.0, f"Frame {t} should be supervised"

    @pytest.mark.L0
    def test_k3_first_three_clean(self):
        """k=3: frames 0,1,2 conditioning; frames 3,4 supervised."""
        gen_data = _make_vision_gen_data(num_frames=5)
        plan = SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[0, 1, 2])
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]))
        mask = packed.vision.condition_mask[0]
        for t in range(3):
            assert mask[t, 0, 0] == 1.0, f"Frame {t} should be conditioning"
        for t in range(3, 5):
            assert mask[t, 0, 0] == 0.0, f"Frame {t} should be supervised"

    @pytest.mark.L0
    def test_condition_mask_shape(self):
        """vision condition_mask shape is (T, 1, 1) per sample."""
        gen_data = _make_vision_gen_data(batch_size=2, num_frames=4)
        plans = [
            SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[0]),
            SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[0, 1]),
        ]
        packed = _pack_tc(gen_data, plans, torch.tensor([0.5, 0.5]))
        for i in range(2):
            mask = packed.vision.condition_mask[i]
            assert mask.shape == (4, 1, 1), f"Sample {i}: expected (4,1,1), got {mask.shape}"

    @pytest.mark.L0
    def test_sigma_eff_zero_for_conditioning_frames(self):
        """sigma_eff = sigma * (1 - cond_mask) = 0 for conditioning frames."""
        gen_data = _make_vision_gen_data(num_frames=5)
        plan = SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[0, 1])
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]))
        sigma = torch.tensor(0.8)  # []
        cond_mask = packed.vision.condition_mask[0]  # [T,1,1]
        effective = sigma * (1.0 - cond_mask)  # [T,1,1]
        assert effective[0, 0, 0] == 0.0, "Frame 0: sigma_eff should be 0"
        assert effective[1, 0, 0] == 0.0, "Frame 1: sigma_eff should be 0"
        assert effective[2, 0, 0] > 0.0, "Frame 2: sigma_eff should be non-zero"


# =============================================================================
# B. Timestep handling
# =============================================================================


class TestTimestepHandling:
    @pytest.mark.L0
    def test_float_scalar_all_frames_same_timestep(self):
        """Float/scalar tensor timestep: all vision frames packed with same timestep."""
        gen_data = _make_vision_gen_data(num_frames=4)
        plan = SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[])
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.75]))
        ts = packed.vision.timesteps
        assert len({float(t) for t in ts}) == 1, "All frames should have the same timestep for scalar input"

    @pytest.mark.L0
    def test_scalar_tensor_backward_compat(self):
        """(B,) tensor doesn't raise; packs successfully."""
        gen_data = _make_vision_gen_data(num_frames=3)
        plan = SequencePlan(has_text=False, has_vision=True, condition_frame_indexes_vision=[])
        # shape (1,) → numel()==1 → .item() → treated as float
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]))
        assert packed.vision.timesteps is not None
        assert len(packed.vision.timesteps) > 0


# =============================================================================
# C. Action conditioning in TC packing
# =============================================================================


class TestActionConditionMask:
    """Action tokens are always clean (condition_mask=1) in TC packing."""

    def _make_action_gen_data(self, num_frames=4, tcf=4):
        """Create gen_data with vision and action tokens."""
        num_action_tokens = (num_frames - 1) * tcf
        x0_tokens_vision = [torch.randn(1, 16, num_frames, 4, 4, dtype=torch.bfloat16)]
        x0_tokens_action = [torch.randn(1, num_action_tokens, 32, dtype=torch.bfloat16)]
        return GenerationDataClean(
            batch_size=1,
            is_image_batch=False,
            x0_tokens_vision=x0_tokens_vision,
            x0_tokens_action=x0_tokens_action,
        )

    @pytest.mark.L0
    def test_action_all_conditioning(self):
        """All action tokens have condition_mask=1 in TC packing."""
        tcf = 4
        gen_data = self._make_action_gen_data(num_frames=4, tcf=tcf)
        plan = SequencePlan(
            has_text=False,
            has_vision=True,
            has_action=True,
            condition_frame_indexes_vision=[0],
            condition_frame_indexes_action=[],
        )
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]), tcf=tcf, action_dim=32)
        assert packed.action is not None
        mask = packed.action.condition_mask[0]
        assert torch.all(mask == 1.0), "All action tokens should be conditioning"
        assert packed.action.mse_loss_indexes.numel() == 0

    @pytest.mark.L0
    def test_action_condition_mask_shape(self):
        """Action condition_mask shape is (N_action_total, 1) where N_action_total = T*tcf."""
        num_frames, tcf = 3, 4
        gen_data = self._make_action_gen_data(num_frames=num_frames, tcf=tcf)
        plan = SequencePlan(
            has_text=False,
            has_vision=True,
            has_action=True,
            condition_frame_indexes_vision=[0],
            condition_frame_indexes_action=[],
        )
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]), tcf=tcf, action_dim=32)
        expected_n = num_frames * tcf  # null + real action tokens
        mask = packed.action.condition_mask[0]
        assert mask.shape == (expected_n, 1), f"Expected ({expected_n},1), got {mask.shape}"

    @pytest.mark.L0
    def test_null_action_tokens_preserve_action_dtype(self):
        """Prepended null action tokens should not upcast real action tokens."""
        num_frames, tcf = 3, 4
        gen_data = self._make_action_gen_data(num_frames=num_frames, tcf=tcf)
        gen_data.x0_tokens_vision[0] = gen_data.x0_tokens_vision[0].float()  # [1,C,T,H,W]
        assert gen_data.x0_tokens_action[0].dtype == torch.bfloat16
        plan = SequencePlan(
            has_text=False,
            has_vision=True,
            has_action=True,
            condition_frame_indexes_vision=[0],
            condition_frame_indexes_action=[],
        )
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]), tcf=tcf, action_dim=32)
        assert packed.action.tokens[0].dtype == torch.bfloat16

    @pytest.mark.L0
    def test_framewise_domains_receive_aligned_null_action_prefix(self) -> None:
        """The null action prefix must not shift mixed-domain transitions."""
        num_frames, tcf = 3, 4
        gen_data = self._make_action_gen_data(num_frames=num_frames, tcf=tcf)
        real_domain_ids = torch.tensor([2, 2, 2, 2, 22, 22, 22, 22], dtype=torch.long)
        gen_data.action_domain_id = [real_domain_ids]
        plan = SequencePlan(
            has_text=False,
            has_vision=True,
            has_action=True,
            condition_frame_indexes_vision=[0],
        )

        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]), tcf=tcf, action_dim=32)

        assert packed.action is not None
        expected = torch.tensor([2, 2, 2, 2, 2, 2, 2, 2, 22, 22, 22, 22])
        torch.testing.assert_close(packed.action.domain_id[0], expected)

    @pytest.mark.L0
    def test_invalid_framewise_domain_length_is_rejected(self) -> None:
        """Malformed mixed-domain metadata fails instead of silently shifting."""
        num_frames, tcf = 3, 4
        gen_data = self._make_action_gen_data(num_frames=num_frames, tcf=tcf)
        gen_data.action_domain_id = [torch.tensor([2, 22], dtype=torch.long)]
        plan = SequencePlan(
            has_text=False,
            has_vision=True,
            has_action=True,
            condition_frame_indexes_vision=[0],
        )

        with pytest.raises(ValueError, match="must cover the real action rows"):
            _pack_tc(gen_data, [plan], torch.tensor([0.5]), tcf=tcf, action_dim=32)

    @pytest.mark.L0
    def test_action_sigma_eff_zero(self):
        """sigma * (1 - action_condition_mask) = 0 for all action tokens."""
        tcf = 4
        gen_data = self._make_action_gen_data(num_frames=3, tcf=tcf)
        plan = SequencePlan(
            has_text=False,
            has_vision=True,
            has_action=True,
            condition_frame_indexes_vision=[0],
            condition_frame_indexes_action=[],
        )
        packed = _pack_tc(gen_data, [plan], torch.tensor([0.5]), tcf=tcf, action_dim=32)
        sigma = torch.tensor(0.7)  # []
        action_mask = packed.action.condition_mask[0]  # [N_action,1]
        effective = sigma * (1.0 - action_mask)  # [N_action,1]
        assert torch.all(effective == 0.0), "Effective sigma for all action tokens must be 0"

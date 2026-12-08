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

import random
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import (
    ModalityData,
    PackedSequence,
    SequencePlan,
    pack_input_sequence,
)
from cosmos_framework.data.sequence_packing.common.modality import (
    ModalityDataBuilder,
    ModalitySpan,
    prepare_attention_mask_per_sample,
)
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequenceBuilder
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import (
    prepare_sequence_pack_metadata,
)
from cosmos_framework.data.sequence_packing.generator.packers import (
    expand_multiview_condition_frame_indexes,
    uses_single_timestep,
)

# =============================================================================
# Test configuration
# =============================================================================

SPECIAL_TOKENS = {
    "eos_token_id": 151645,
    "start_of_generation": 151652,
    "end_of_generation": 151653,
}


def build_sequence_plan_from_mode(
    mode: str,
    video_length: int,
    action_length: int,
    has_text: bool = True,
    video_temporal_downsample: int = 4,
    num_history_actions: int = 0,
) -> SequencePlan:
    """Build the literal plan fixtures needed by RF-016 packing tests."""
    if mode not in {"forward_dynamics", "inverse_dynamics", "wam", "policy"}:
        raise ValueError(f"Unsupported test mode: {mode}")
    condition_frame_indexes_vision = (
        list(range(0, (video_length - 1) // video_temporal_downsample + 1)) if mode == "inverse_dynamics" else [0]
    )
    condition_frame_indexes_action = list(range(action_length)) if mode == "forward_dynamics" else []
    return SequencePlan(
        has_text=has_text,
        has_vision=True,
        has_action=True,
        condition_frame_indexes_vision=condition_frame_indexes_vision,
        condition_frame_indexes_action=condition_frame_indexes_action,
        action_start_frame_offset=1 - num_history_actions,
    )


@dataclass
class SplitInfo:
    """Minimal split-layout value used by the data-owned attention-mask test."""

    split_lens: list[int]
    attn_modes: list[str]
    sample_lens: list[int]
    actual_len: int

    def __post_init__(self) -> None:
        assert sum(self.sample_lens) == sum(self.split_lens)
        assert self.actual_len == sum(self.sample_lens)


@pytest.mark.L0
def test_sequence_packing_package_preserves_public_imports():
    """The package facade exposes the high-level sequence-packing API."""
    import cosmos_framework.data.sequence_packing as sequence_packing

    missing_exports = [name for name in sequence_packing.__all__ if not hasattr(sequence_packing, name)]
    assert missing_exports == []

    for name in sequence_packing.__all__:
        getattr(sequence_packing, name)


@pytest.mark.L0
def test_sequence_packing_builders_are_append_friendly_lists() -> None:
    """Builder state keeps append-friendly Python lists until finalization."""
    builder = PackedSequenceBuilder()
    assert isinstance(builder.text_ids, list)
    assert isinstance(builder.text_indexes, list)
    assert isinstance(builder.position_ids, list)
    assert isinstance(builder.label_ids, list)
    assert isinstance(builder.ce_loss_indexes, list)
    assert isinstance(builder.ce_loss_weights, list)

    for method_name in [
        "append_text_span",
        "pack_text_tokens",
        "pack_vision_tokens",
        "pack_action_tokens",
        "pack_sound_tokens",
        "append_vision_span",
        "append_action_span",
        "append_sound_span",
    ]:
        assert callable(getattr(builder, method_name))
    assert callable(getattr(builder, "_append_modality_span"))
    assert not hasattr(builder, "pack_supertokens_temporal_causal")

    vision = builder.ensure_vision()
    action = builder.ensure_action()
    sound = builder.ensure_sound()
    for modality in [vision, action, sound]:
        assert isinstance(modality, ModalityDataBuilder)
        assert isinstance(modality.spans, list)
        assert isinstance(modality.sequence_indexes, list)
        assert isinstance(modality.timesteps, list)
        assert isinstance(modality.mse_loss_indexes, list)
        assert isinstance(modality.tokens, list)
        assert isinstance(modality.condition_mask, list)
        assert isinstance(modality.noisy_frame_indexes, list)

    vision.sequence_indexes.append(0)
    vision.timesteps.append(0.5)
    vision.mse_loss_indexes.append(0)
    assert vision.sequence_indexes == [0]
    assert vision.timesteps == [0.5]
    assert vision.mse_loss_indexes == [0]


@pytest.mark.L0
def test_sequence_builder_append_modality_span_wrappers() -> None:
    """Modality-specific append helpers bind spans to the expected builders."""
    builder = PackedSequenceBuilder()

    vision_indexes = builder.append_vision_span(
        2,
        torch.zeros((3, 2), dtype=torch.long),  # [3,2]
        payload_index=0,
        payload_start=0,
        payload_shape=(1, 1, 2),
    )
    action_indexes = builder.append_action_span(
        1,
        torch.zeros((3, 1), dtype=torch.long),  # [3,1]
        payload_index=0,
        payload_start=0,
        payload_shape=(1,),
    )
    sound_indexes = builder.append_sound_span(
        1,
        torch.zeros((3, 1), dtype=torch.long),  # [3,1]
        payload_index=0,
        payload_start=0,
        payload_shape=(1, 1, 1),
    )

    assert builder.vision is not None
    assert builder.action is not None
    assert builder.sound is not None
    assert vision_indexes == [0, 1]
    assert action_indexes == [2]
    assert sound_indexes == [3]
    assert builder.vision.sequence_indexes == [0, 1]
    assert builder.action.sequence_indexes == [2]
    assert builder.sound.sequence_indexes == [3]
    assert builder.vision.spans[0].payload_shape == (1, 1, 2)
    assert builder.action.spans[0].payload_shape == (1,)
    assert builder.sound.spans[0].payload_shape == (1, 1, 1)
    assert builder.current_seq_index == 4


@pytest.mark.L0
def test_sequence_packing_returns_finalized_packed_sequence() -> None:
    """pack_input_sequence returns finalized model-facing tensors and list-shaped payload metadata."""
    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        special_tokens,
    ) = _create_pack_input_sequence_args_image(batch_size=1, device="cpu")

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
    )

    assert isinstance(packed, PackedSequence)
    assert not isinstance(packed, PackedSequenceBuilder)
    assert not hasattr(packed, "current_seq_index")
    assert not hasattr(packed, "current_position_id_legacy_rope")
    assert not hasattr(packed, "_use_mrope")
    assert isinstance(packed.text_ids, torch.Tensor)
    assert isinstance(packed.text_indexes, torch.Tensor)
    assert isinstance(packed.position_ids, torch.Tensor)
    assert packed.uses_single_timestep
    assert isinstance(packed.label_ids, torch.Tensor)
    assert isinstance(packed.ce_loss_indexes, torch.Tensor)
    assert isinstance(packed.ce_loss_weights, torch.Tensor)

    assert packed.vision is not None
    assert isinstance(packed.vision, ModalityData)
    assert not isinstance(packed.vision, ModalityDataBuilder)
    assert isinstance(packed.vision.sequence_indexes, torch.Tensor)
    assert isinstance(packed.vision.timesteps, torch.Tensor)
    assert isinstance(packed.vision.mse_loss_indexes, torch.Tensor)
    assert isinstance(packed.vision.spans, list)
    assert isinstance(packed.vision.tokens, list)
    assert isinstance(packed.vision.condition_mask, list)
    assert isinstance(packed.vision.noisy_frame_indexes, list)
    assert isinstance(packed.vision.token_shapes, list)


@pytest.mark.L0
def test_sequence_packing_marks_multi_value_timestep_inputs() -> None:
    """Packing records when timestep embedding cannot be shared from one scalar input."""
    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        special_tokens,
    ) = _create_pack_input_sequence_args_image(batch_size=2, device="cpu")
    assert input_timesteps.numel() == 2
    input_timesteps = torch.tensor([0.25, 0.75], dtype=torch.float32)  # [B]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
    )

    assert not packed.uses_single_timestep


@pytest.mark.L0
def test_finalized_sequence_packing_assertions_reject_builder_shaped_fields() -> None:
    """Finalized containers reject list-backed index fields and builder modalities."""
    with pytest.raises(AssertionError):
        ModalityData(
            sequence_indexes=[],
            timesteps=torch.empty(0, dtype=torch.float32),  # [0]
            mse_loss_indexes=torch.empty(0, dtype=torch.long),  # [0]
        )

    with pytest.raises(AssertionError):
        PackedSequence(
            text_ids=[],
            text_indexes=torch.empty(0, dtype=torch.long),  # [0]
            position_ids=torch.empty(0, dtype=torch.long),  # [0]
        )

    with pytest.raises(AssertionError):
        PackedSequence(vision=ModalityDataBuilder())


@pytest.mark.L0
def test_text_only_sequence_packing_finalizes_without_modalities() -> None:
    """Text-only packing keeps current split semantics and returns no modality data."""
    input_text_indexes = [[3, 4]]
    sequence_plans = [SequencePlan(has_text=True)]
    gen_data_clean = GenerationDataClean(batch_size=1, is_image_batch=True)
    input_timesteps = torch.zeros(1, dtype=torch.float32)  # [B]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=SPECIAL_TOKENS,
    )

    assert isinstance(packed, PackedSequence)
    assert packed.vision is None
    assert packed.action is None
    assert packed.sound is None
    assert packed.sequence_length == 3
    assert packed.sample_lens == [3]
    assert packed.split_lens == [3, 0]
    assert packed.attn_modes == ["causal", "full"]
    assert torch.equal(packed.text_ids, torch.tensor([3, 4, SPECIAL_TOKENS["eos_token_id"]]))  # [3]
    assert torch.equal(packed.text_indexes, torch.arange(3))  # [3]
    expected_position_ids = torch.arange(3, dtype=packed.position_ids.dtype).repeat(3, 1)  # [3,3]
    assert torch.equal(packed.position_ids, expected_position_ids)  # [3,3]
    assert torch.equal(packed.label_ids, torch.tensor([4, SPECIAL_TOKENS["eos_token_id"]]))  # [2]
    assert torch.equal(packed.ce_loss_indexes, torch.arange(2))  # [2]
    assert torch.equal(packed.ce_loss_weights, torch.ones(2))  # [2]


@dataclass
class PackingTestConfig:
    """Bundles all test parameters for sequence packing tests."""

    text_length: int = 2
    num_video_frames: int = 2
    resolution: int = 32
    vae_spatial_downsample: int = 16
    vae_temporal_downsample: int = 1
    batch_size: int = 2
    action_dim: int = 9
    latent_channels: int = 16

    @property
    def latent_t(self) -> int:
        return 1 + self.num_video_frames // self.vae_temporal_downsample

    @property
    def patch_h(self) -> int:
        return self.resolution // self.vae_spatial_downsample

    @property
    def patch_w(self) -> int:
        return self.resolution // self.vae_spatial_downsample

    @property
    def num_vision_tokens(self) -> int:
        return self.latent_t * self.patch_h * self.patch_w

    @property
    def num_action_tokens(self) -> int:
        return self.num_video_frames

    @property
    def len_text(self) -> int:
        return self.text_length + 2  # text + EOS + BOV


DEFAULT_CONFIG = PackingTestConfig()

FPS_MROPE_CONFIG = PackingTestConfig(
    num_video_frames=8,
    vae_temporal_downsample=4,
)


# =============================================================================
# Helper functions
# =============================================================================


def _create_pack_input_sequence_args_image(
    batch_size: int, device: str, cast_input_text_indexes_to_tensor: bool = False
) -> tuple[list[list[int]] | torch.Tensor, list[SequencePlan], GenerationDataClean, torch.Tensor, dict[str, int]]:
    """Create arguments for pack_input_sequence for image batch tests."""
    random.seed(0)
    input_text_indexes = [[random.randint(0, 10) for _ in range(77)] for _ in range(batch_size)]
    if cast_input_text_indexes_to_tensor:
        input_text_indexes = torch.tensor(input_text_indexes, device=device)  # [batch_size,77]
    T, H, W = 1, 256, 256
    input_images_or_videos = [
        torch.randn((batch_size, 3, 1, 256, 256), dtype=torch.bfloat16, device=device)
    ]  # [B,3,1,256,256]
    input_timesteps = torch.randn((batch_size,), dtype=torch.float32, device=device)  # [B]
    vae_spatial_downsample = 16
    vae_temporal_downsample = 4

    # Create SequencePlan for each sample
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_action=False,
            condition_frame_indexes_vision=[],
            condition_frame_indexes_action=[],
        )
        for _ in range(batch_size)
    ]

    # Create GenerationDataClean
    # x0_tokens_vision should be a list of tensors, each with shape (1, C, T', H', W')
    x0_tokens_vision = [
        torch.randn(
            1, 16, T // vae_temporal_downsample + 1, H // vae_spatial_downsample, W // vae_spatial_downsample
        )  # [1,16,T',H',W']
        for _ in range(batch_size)
    ]
    gen_data_clean = GenerationDataClean(
        batch_size=batch_size,
        is_image_batch=True,
        raw_state_vision=input_images_or_videos,
        x0_tokens_vision=x0_tokens_vision,
    )

    return (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        SPECIAL_TOKENS,
    )


def _create_pack_input_sequence_args_action(
    cfg: PackingTestConfig, device: str, list_of_modes: list[str] | None = None
) -> tuple[list[list[int]], list[SequencePlan], GenerationDataClean, torch.Tensor, dict[str, int]]:
    """Create arguments for pack_input_sequence for Action video batch tests."""
    random.seed(0)
    input_text_indexes = [[random.randint(0, 10) for _ in range(cfg.text_length)] for _ in range(cfg.batch_size)]

    input_images_or_videos = torch.randn(
        (cfg.batch_size, 3, 1 + cfg.num_video_frames, cfg.resolution, cfg.resolution),
        dtype=torch.bfloat16,
        device=device,
    )  # [B,3,1+num_video_frames,resolution,resolution]
    input_timesteps = torch.randn((cfg.batch_size,), dtype=torch.float32, device="cpu")  # [B]

    if list_of_modes is None:
        list_of_modes = ["forward_dynamics"] * cfg.batch_size

    input_actions = torch.randn(
        (cfg.batch_size, cfg.num_video_frames, cfg.action_dim), dtype=torch.bfloat16, device=device
    )  # [B,num_video_frames,action_dim]

    video_length = 1 + cfg.num_video_frames
    action_length = cfg.num_video_frames

    sequence_plans = [
        build_sequence_plan_from_mode(
            mode=mode,
            video_length=video_length,
            action_length=action_length,
            has_text=True,
            video_temporal_downsample=cfg.vae_temporal_downsample,
        )
        for mode in list_of_modes
    ]

    x0_tokens_vision = [
        torch.randn(1, cfg.latent_channels, cfg.latent_t, cfg.patch_h, cfg.patch_w)  # [1,C,latent_t,patch_h,patch_w]
        for _ in range(cfg.batch_size)
    ]
    x0_tokens_action = [input_actions[i].cpu() for i in range(cfg.batch_size)]
    gen_data_clean = GenerationDataClean(
        batch_size=cfg.batch_size,
        is_image_batch=False,
        raw_state_vision=input_images_or_videos.cpu(),
        x0_tokens_vision=x0_tokens_vision,
        raw_state_action=input_actions.cpu(),
        x0_tokens_action=x0_tokens_action,
    )

    return (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        SPECIAL_TOKENS,
    )


def _format_bool_mask(mask: torch.Tensor, row_breaks: list[int], col_breaks: list[int]) -> str:
    """Pretty-print a boolean attention mask using 1/0 with optional split separators."""
    assert mask.ndim == 2
    assert mask.shape[0] == mask.shape[1]
    n = mask.shape[0]

    row_break_set = set(row_breaks)
    col_break_set = set(col_breaks)

    lines: list[str] = []
    for r in range(n):
        if r in row_break_set:
            # A horizontal separator with approximate width (including vertical separators)
            lines.append("-" * (n + len([c for c in range(n) if c in col_break_set])))
        chars: list[str] = []
        for c in range(n):
            if c in col_break_set:
                chars.append("|")
            chars.append("1" if bool(mask[r, c].item()) else "0")
        lines.append("".join(chars))
    return "\n".join(lines)


def _span_tuple(span: ModalitySpan) -> tuple[int, int, int, int, int, tuple[int, ...]]:
    """Return the stable public fields of a modality span."""
    return (
        span.sequence_start,
        span.sequence_len,
        span.payload_index,
        span.payload_start,
        span.payload_len,
        span.payload_shape,
    )


# =============================================================================
# Basic sequence packing tests (image batch)
# =============================================================================


@pytest.mark.L0
def test_expand_multiview_condition_frame_indexes() -> None:
    assert (
        expand_multiview_condition_frame_indexes([], condition_view_indexes_vision=None, num_views=4, latent_t=8) == []
    )
    assert expand_multiview_condition_frame_indexes(
        [0], condition_view_indexes_vision=None, num_views=1, latent_t=8
    ) == [0]
    assert expand_multiview_condition_frame_indexes(
        [0], condition_view_indexes_vision=None, num_views=4, latent_t=8
    ) == [0, 2, 4, 6]
    assert expand_multiview_condition_frame_indexes(
        [0, 1], condition_view_indexes_vision=None, num_views=4, latent_t=8
    ) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert expand_multiview_condition_frame_indexes(
        [0],
        condition_view_indexes_vision=[1],
        num_views=3,
        latent_t=6,
    ) == [0, 2, 3, 4]


@pytest.mark.L0
def test_multiview_condition_frame_indexes_expand_at_pack_time() -> None:
    """Per-view-local conditioning applies to every camera in camera-major latents."""
    input_text_indexes = [[10]]
    sequence_plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])]
    input_timesteps = torch.tensor([0.25], dtype=torch.float32)
    vision_tokens = torch.zeros(1, 1, 8, 1, 1, dtype=torch.float32)  # 4 views x 2 latent frames
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision_tokens],
        num_views_per_vision_item=[4],
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
    )

    assert packed.vision is not None
    expected_condition_mask = torch.tensor([[[1.0]], [[0.0]], [[1.0]], [[0.0]], [[1.0]], [[0.0]], [[1.0]], [[0.0]]])
    assert torch.equal(packed.vision.condition_mask[0], expected_condition_mask)


@pytest.mark.L0
def test_multimodal_sequence_packing_preserves_exact_payloads_and_metadata() -> None:
    """A tiny multimodal sample packs deterministic values into the expected token layout."""
    input_text_indexes = [[10, 11]]
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
            has_action=True,
            condition_frame_indexes_action=[1],
            has_sound=True,
            condition_frame_indexes_sound=[0, 2],
        )
    ]
    input_timesteps = torch.tensor([0.25], dtype=torch.float32)  # [B]
    vision_tokens = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 1, 2)  # [1,C,T,H,W]
    action_tokens = torch.arange(6, dtype=torch.float32).reshape(3, 2)  # [T_action,D]
    sound_tokens = torch.arange(6, dtype=torch.float32).reshape(2, 3)  # [C,T_sound]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision_tokens],
        x0_tokens_action=[action_tokens],
        x0_tokens_sound=[sound_tokens],
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
    )

    assert packed.sequence_length == 14
    assert packed.sample_lens == [14]
    assert packed.split_lens == [4, 10]
    assert packed.attn_modes == ["causal", "full"]
    assert not packed.is_image_batch

    expected_text_ids = torch.tensor(
        [10, 11, SPECIAL_TOKENS["eos_token_id"], SPECIAL_TOKENS["start_of_generation"]]
    )  # [4]
    expected_text_indexes = torch.arange(4, dtype=torch.long)  # [4]
    expected_label_ids = torch.tensor([11, SPECIAL_TOKENS["eos_token_id"]])  # [2]
    expected_ce_loss_indexes = torch.tensor([0, 1])  # [2]
    expected_ce_loss_weights = torch.ones(2)  # [2]
    assert packed.text_ids.shape == (4,)
    assert packed.text_indexes.shape == (4,)
    assert torch.equal(packed.text_ids, expected_text_ids)  # [4]
    assert torch.equal(packed.text_indexes, expected_text_indexes)  # [4]
    assert torch.equal(packed.label_ids, expected_label_ids)  # [2]
    assert torch.equal(packed.ce_loss_indexes, expected_ce_loss_indexes)  # [2]
    assert torch.equal(packed.ce_loss_weights, expected_ce_loss_weights)  # [2]

    expected_position_ids = torch.tensor(
        [
            [0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 7, 4, 5, 6],
            [0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 2, 3, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )  # [3,14]
    assert packed.position_ids.shape == (3, 14)
    assert torch.equal(packed.position_ids, expected_position_ids)  # [3,14]

    assert packed.vision is not None
    expected_vision_indexes = torch.tensor([4, 5, 6, 7])  # [4]
    expected_vision_mse_indexes = torch.tensor([6, 7])  # [2]
    expected_vision_timesteps = torch.tensor([0.25, 0.25])  # [2]
    expected_vision_condition_mask = torch.tensor([[[1.0]], [[0.0]]])  # [T,1,1]
    expected_vision_noisy_frames = torch.tensor([1])  # [N_noisy_frames]
    assert packed.vision.token_shapes == [(2, 1, 2)]
    assert len(packed.vision.tokens) == 1
    assert packed.vision.tokens[0].shape == (1, 1, 2, 1, 2)
    assert packed.vision.condition_mask[0].shape == (2, 1, 1)
    assert torch.equal(packed.vision.tokens[0], vision_tokens)  # [1,C,T,H,W]
    assert torch.equal(packed.vision.sequence_indexes, expected_vision_indexes)  # [4]
    assert torch.equal(packed.vision.mse_loss_indexes, expected_vision_mse_indexes)  # [2]
    assert torch.equal(packed.vision.timesteps, expected_vision_timesteps)  # [2]
    assert torch.equal(packed.vision.condition_mask[0], expected_vision_condition_mask)  # [T,1,1]
    assert torch.equal(packed.vision.noisy_frame_indexes[0], expected_vision_noisy_frames)  # [N_noisy_frames]
    assert [_span_tuple(span) for span in packed.vision.spans] == [
        (4, 2, 0, 0, 2, (1, 1, 2)),
        (6, 2, 0, 2, 2, (1, 1, 2)),
    ]

    assert packed.action is not None
    expected_action_indexes = torch.tensor([8, 9, 10])  # [3]
    expected_action_mse_indexes = torch.tensor([8, 10])  # [2]
    expected_action_timesteps = torch.tensor([0.25, 0.25])  # [2]
    expected_action_condition_mask = torch.tensor([[0.0], [1.0], [0.0]])  # [T_action,1]
    expected_action_noisy_frames = torch.tensor([0, 2])  # [N_noisy_action_frames]
    assert packed.action.token_shapes == [(3,)]
    assert len(packed.action.tokens) == 1
    assert packed.action.tokens[0].shape == (3, 2)
    assert packed.action.condition_mask[0].shape == (3, 1)
    assert torch.equal(packed.action.tokens[0], action_tokens)  # [T_action,D]
    assert torch.equal(packed.action.sequence_indexes, expected_action_indexes)  # [3]
    assert torch.equal(packed.action.mse_loss_indexes, expected_action_mse_indexes)  # [2]
    assert torch.equal(packed.action.timesteps, expected_action_timesteps)  # [2]
    assert torch.equal(packed.action.condition_mask[0], expected_action_condition_mask)  # [T_action,1]
    assert torch.equal(packed.action.noisy_frame_indexes[0], expected_action_noisy_frames)  # [N_noisy_action_frames]
    assert [_span_tuple(span) for span in packed.action.spans] == [
        (8, 1, 0, 0, 1, (1,)),
        (9, 1, 0, 1, 1, (1,)),
        (10, 1, 0, 2, 1, (1,)),
    ]

    assert packed.sound is not None
    expected_sound_indexes = torch.tensor([11, 12, 13])  # [3]
    expected_sound_mse_indexes = torch.tensor([12])  # [1]
    expected_sound_timesteps = torch.tensor([0.25])  # [1]
    expected_sound_condition_mask = torch.tensor([[1.0], [0.0], [1.0]])  # [T_sound,1]
    expected_sound_noisy_frames = torch.tensor([1])  # [N_noisy_sound_frames]
    assert packed.sound.token_shapes == [(3, 1, 1)]
    assert len(packed.sound.tokens) == 1
    assert packed.sound.tokens[0].shape == (2, 3)
    assert packed.sound.condition_mask[0].shape == (3, 1)
    assert torch.equal(packed.sound.tokens[0], sound_tokens)  # [C,T_sound]
    assert torch.equal(packed.sound.sequence_indexes, expected_sound_indexes)  # [3]
    assert torch.equal(packed.sound.mse_loss_indexes, expected_sound_mse_indexes)  # [1]
    assert torch.equal(packed.sound.timesteps, expected_sound_timesteps)  # [1]
    assert torch.equal(packed.sound.condition_mask[0], expected_sound_condition_mask)  # [T_sound,1]
    assert torch.equal(packed.sound.noisy_frame_indexes[0], expected_sound_noisy_frames)  # [N_noisy_sound_frames]
    assert [_span_tuple(span) for span in packed.sound.spans] == [
        (11, 1, 0, 0, 1, (1, 1, 1)),
        (12, 1, 0, 1, 1, (1, 1, 1)),
        (13, 1, 0, 2, 1, (1, 1, 1)),
    ]


@pytest.mark.L0
@pytest.mark.GPU
def test_sequence_packing_fails_when_input_timesteps_cuda_tensor_given():
    """Test that pack_input_sequence raises ValueError when CUDA timesteps are provided."""
    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps_cuda,
        special_tokens,
    ) = _create_pack_input_sequence_args_image(2, "cuda")

    with pytest.raises(ValueError):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps_cuda,
            special_tokens=special_tokens,
        )


@pytest.mark.L0
@pytest.mark.GPU
def test_sequence_packing_fails_when_input_text_indexes_cuda_tensor_given():
    """Test that pack_input_sequence raises ValueError when CUDA vision tensors are provided."""
    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        special_tokens,
    ) = _create_pack_input_sequence_args_image(2, "cpu", cast_input_text_indexes_to_tensor=True)

    with pytest.raises(ValueError):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
        )


@pytest.mark.L0
def test_sequence_packing_passes_when_no_cuda_tensor_given():
    """Test that pack_input_sequence works correctly with CPU tensors."""
    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        special_tokens,
    ) = _create_pack_input_sequence_args_image(2, "cpu")

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
    )
    assert packed.vision is not None
    assert packed.vision.condition_mask is not None


# =============================================================================
# Action sequence packing tests
# =============================================================================

"""
pytest -v -s projects/cosmos3/cosmos3/unit_tests/test_sequence_packing.py::test_action_sequence_packing
"""


@pytest.mark.L0
@pytest.mark.parametrize(
    ("mode", "expected_has_noisy_actions"),
    [
        ("forward_dynamics", False),
        ("inverse_dynamics", True),
        ("wam", True),
    ],
)
def test_action_denoising_is_derived_from_packed_targets(
    mode: str,
    expected_has_noisy_actions: bool,
) -> None:
    """Packed supervision metadata, not attention mode, determines whether actions are denoised."""
    cfg = DEFAULT_CONFIG
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _create_pack_input_sequence_args_action(cfg, "cpu", list_of_modes=[mode] * cfg.batch_size)
    )

    packed_data = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=False,
    )

    assert packed_data.action is not None
    assert (packed_data.action.mse_loss_indexes.numel() > 0) is expected_has_noisy_actions


@pytest.mark.L0
def test_action_valid_mask_survives_sequence_packing() -> None:
    cfg = DEFAULT_CONFIG
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _create_pack_input_sequence_args_action(cfg, "cpu", list_of_modes=["wam"] * cfg.batch_size)
    )
    masks = [torch.tensor([True, False, True, False])] * cfg.batch_size
    gen_data_clean.raw_action_dim = [torch.tensor(cfg.action_dim)] * cfg.batch_size
    gen_data_clean.action_valid_mask = masks

    packed_data = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=False,
    )

    assert packed_data.action is not None
    assert packed_data.action.action_valid_mask is not None
    for actual, expected in zip(packed_data.action.action_valid_mask, masks):
        torch.testing.assert_close(actual, expected)


@pytest.mark.L0
def test_action_sequence_packing():
    """End-to-end test of Action sequence packing across all dynamics modes.

    Uses DEFAULT_CONFIG (text_length=2, num_video_frames=2, resolution=32,
    vae_spatial_downsample=16, vae_temporal_downsample=1, batch_size=2).

    Derived dimensions:
        latent_t  = 1 + 2//1 = 3          (conditioning frame + 2 video frames)
        patch_h   = 32 // 16 = 2
        patch_w   = 32 // 16 = 2
        num_vision_tokens  = 3 * 2 * 2 = 12
        num_action_tokens  = 2             (one per raw video frame)
        num_clean_vision   = 2 * 2 = 4    (conditioning frame only)

    Per-sample token layout (forward_dynamics mode, 18 tokens):

        Segment     Tokens                                                    Count
        ──────────  ────────────────────────────────────────────────────────   ─────
        Text        t0  t1  EOS  BOV                                            4
        Vision      v0  v1  v2  v3 | v4  v5  v6  v7 | v8  v9  v10 v11         12
                    ── frame 0 ──   ── frame 1 ──      ── frame 2 ──
        Action      a0  a1                                                      2

    Position IDs (unified mRoPE temporal row):
        Text:       0   1   2    3
        Vision:     4   4   4    4    5    5    5    5    6    6    6    6
        Action:     5   6

    MSE loss targets by mode:
        forward_dynamics : V* = v4..v11 (frames 1-2, noisy vision)
        inverse_dynamics : A* = a0..a1  (noisy action)
        WAM             : V* + A*
    """
    cfg = DEFAULT_CONFIG
    # -------------------------------------------------------------------------
    # 1. Setup Expected Dimensions & Lengths
    # -------------------------------------------------------------------------

    num_vision_tokens = cfg.num_vision_tokens
    num_action_tokens = cfg.num_action_tokens
    num_clean_vision_tokens = cfg.patch_h * cfg.patch_w

    # Text Section: [Text Tokens] + [EOS]
    len_text_section = cfg.text_length + 1
    # Vision Section: [BOV] + [Vision Tokens]
    len_vision_section = 1 + num_vision_tokens
    # Action Section: [Action Tokens]
    len_action_section = num_action_tokens

    total_sample_length = len_text_section + len_vision_section + len_action_section

    for list_of_modes in [
        ["forward_dynamics"] * cfg.batch_size,
        ["inverse_dynamics"] * cfg.batch_size,
        ["wam"] * cfg.batch_size,
        ["forward_dynamics", "inverse_dynamics"],
        ["forward_dynamics", "wam"],
        ["inverse_dynamics", "wam"],
    ]:
        assert len(list_of_modes) == cfg.batch_size, "Length of list_of_modes must be equal to batch_size"
        print("------- list_of_modes: ", list_of_modes, "-------")

        (
            input_text_indexes,
            sequence_plans,
            gen_data_clean,
            input_timesteps,
            special_tokens,
        ) = _create_pack_input_sequence_args_action(cfg, "cpu", list_of_modes=list_of_modes)

        # Run packing function with new interface
        packed_data = pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            include_end_of_generation_token=False,
        )

        print("text_ids: ", packed_data.text_ids)
        print("ce_loss_indexes: ", packed_data.ce_loss_indexes)
        print("text_indexes: ", packed_data.text_indexes)
        print("position_ids: ", packed_data.position_ids)

        # Calculate expected lengths iteratively based on modes
        expected_noisy_vision_len = 0
        expected_noisy_action_len = 0
        expected_total_sequence_length = 0
        total_vision_tokens_length = 0
        total_action_tokens_length = 0
        for mode in list_of_modes:
            expected_total_sequence_length += total_sample_length
            # All modes have vision tokens
            total_vision_tokens_length += num_vision_tokens
            total_action_tokens_length += num_action_tokens

            if mode in ["forward_dynamics", "wam"]:
                # These modes: only frames 1+ are noisy (first frame is clean)
                expected_noisy_vision_len += num_vision_tokens - num_clean_vision_tokens

            if mode in ["inverse_dynamics", "wam"]:
                expected_noisy_action_len += num_action_tokens

        # ---------------------------------------------------------------------
        # 2. Verify Overall Packed Shapes
        # ---------------------------------------------------------------------

        # Expected total length of `text_ids` (symbolic tokens only)
        # Structure per sample: [Text] + [EOS] + [BOV] = text_length + 2
        # Note: VAE latents are NOT included in text_ids.
        expected_text_ids_len = cfg.len_text * cfg.batch_size

        # Print shapes for debugging (visible with -s flag)
        from dataclasses import fields

        for f in fields(packed_data):
            value = getattr(packed_data, f.name)
            if isinstance(value, torch.Tensor):
                print(f"{f.name}: {value.shape}")
            else:
                print(f"{f.name}: {value}")

        # Check 1: text_ids length
        assert packed_data.text_ids.shape[0] == expected_text_ids_len, (
            f"text_ids length mismatch. Expected {expected_text_ids_len}, got {packed_data.text_ids.shape[0]}"
        )

        # Check 2: sequence_indexes_vision length (vision only)
        # Should sum up all vision tokens across the batch
        assert packed_data.vision is not None
        assert packed_data.vision.sequence_indexes.shape[0] == total_vision_tokens_length, (
            f"sequence_indexes length mismatch: expected {total_vision_tokens_length}, "
            f"got {packed_data.vision.sequence_indexes.shape[0]}"
        )

        # Check 2b: sequence_indexes_action length (action only)
        # Should sum up all action tokens across the batch (video mode has no action tokens)
        if total_action_tokens_length > 0:
            assert packed_data.action is not None
            assert packed_data.action.sequence_indexes.shape[0] == total_action_tokens_length, (
                f"sequence_indexes length mismatch: expected {total_action_tokens_length}, "
                f"got {packed_data.action.sequence_indexes.shape[0]}"
            )
        else:
            assert packed_data.action is None, "action should be None when no action tokens"

        # Check 3: sequence_length
        # Should sum up text, special tokens, vision tokens, and action tokens across batch
        assert packed_data.sequence_length == expected_total_sequence_length, (
            f"sequence_length mismatch: expected {expected_total_sequence_length}, got {packed_data.sequence_length}"
        )

        # Check 4: split_lens and sample_lens consistency
        assert sum(packed_data.split_lens) == expected_total_sequence_length, (
            f"split_lens sum mismatch: expected {expected_total_sequence_length}, got {sum(packed_data.split_lens)}"
        )
        assert sum(packed_data.sample_lens) == expected_total_sequence_length, (
            f"sample_lens sum mismatch: expected {expected_total_sequence_length}, got {sum(packed_data.sample_lens)}"
        )

        # ---------------------------------------------------------------------
        # 3. Verify Loss Indexes (MSE) - Per Modality
        # ---------------------------------------------------------------------
        # Check that MSE loss is applied to the correct subset of tokens (V* and/or A*)

        # Vision MSE loss indexes and timesteps
        assert packed_data.vision.mse_loss_indexes.shape[0] == expected_noisy_vision_len, (
            f"mse_loss_indexes length mismatch: expected {expected_noisy_vision_len}, "
            f"got {packed_data.vision.mse_loss_indexes.shape[0]}"
        )
        assert packed_data.vision.timesteps.shape[0] == expected_noisy_vision_len, (
            f"timesteps length mismatch: expected {expected_noisy_vision_len}, "
            f"got {packed_data.vision.timesteps.shape[0]}"
        )

        # Action MSE loss indexes and timesteps
        if total_action_tokens_length > 0:
            assert packed_data.action is not None
            assert packed_data.action.mse_loss_indexes.shape[0] == expected_noisy_action_len, (
                f"mse_loss_indexes length mismatch: expected {expected_noisy_action_len}, "
                f"got {packed_data.action.mse_loss_indexes.shape[0]}"
            )
            assert packed_data.action.timesteps.shape[0] == expected_noisy_action_len, (
                f"timesteps length mismatch: expected {expected_noisy_action_len}, "
                f"got {packed_data.action.timesteps.shape[0]}"
            )

        # ---------------------------------------------------------------------
        # 4. Verify Attention Modes
        # ---------------------------------------------------------------------
        # Structure: Alternating [Text Split] and [Vision/Action Split]
        # Text uses "causal" attention. Vision/Action uses "full" attention.

        assert len(packed_data.attn_modes) == len(packed_data.split_lens)

        # Check the first batch_size pairs (ignoring potential padding splits at the end)
        for i in range(cfg.batch_size):
            # Even indices: Text part -> "causal"
            assert packed_data.attn_modes[2 * i] == "causal", (
                f"Expected causal attention for text split at index {2 * i}"
            )
            # Odd indices: Vision/Action part -> "full"
            assert packed_data.attn_modes[2 * i + 1] == "full", (
                f"Expected full attention for vision/action split at index {2 * i + 1}"
            )

        # ---------------------------------------------------------------------
        # 6. Detailed Structure Check (Sample 0)
        # ---------------------------------------------------------------------
        # Validate exact token content and indices for the first sample in the batch.
        first_mode = list_of_modes[0]

        # A. Check text_ids sequence
        # Expected: [Text...] -> EOS -> BOV
        sample_0_text_ids = packed_data.text_ids[0 : cfg.len_text]

        assert sample_0_text_ids[cfg.text_length] == SPECIAL_TOKENS["eos_token_id"], "Missing EOS token"
        assert sample_0_text_ids[cfg.text_length + 1] == SPECIAL_TOKENS["start_of_generation"], (
            "Missing start-of-generation token"
        )

        # B. Check text_indexes mapping
        sample_0_indexes = packed_data.text_indexes[0 : cfg.len_text]

        expected_text_indices = torch.arange(cfg.text_length + 1)  # [text_length+1]
        assert torch.all(sample_0_indexes[0 : cfg.text_length + 1] == expected_text_indices), "Text indices mismatch"

        bov_index = cfg.text_length + 1
        assert sample_0_indexes[cfg.text_length + 1] == bov_index, "BOV index mismatch"

        # C. Check sequence_indexes mapping (vision only)
        # This maps the Vision tokens to their absolute positions.

        # Vision indices range
        vision_indices_start = bov_index + 1
        vision_indices_end = vision_indices_start + num_vision_tokens
        expected_vision_indices = torch.arange(vision_indices_start, vision_indices_end)  # [num_vision_tokens]

        # Extract corresponding VAE indices for Sample 0
        sample_0_vae_indexes = packed_data.vision.sequence_indexes[0:num_vision_tokens]

        # Verify Vision tokens
        assert torch.all(sample_0_vae_indexes == expected_vision_indices), "Vision VAE indices mismatch"

        # C2. Check sequence_indexes mapping (action only)
        # This maps the Action tokens to their absolute positions.
        action_indices_start = vision_indices_end
        action_indices_end = action_indices_start + num_action_tokens
        expected_action_indices = torch.arange(action_indices_start, action_indices_end)  # [num_action_tokens]

        # Extract corresponding Action indices for Sample 0
        sample_0_action_indexes = packed_data.action.sequence_indexes[0:num_action_tokens]

        # Verify Action tokens
        assert torch.all(sample_0_action_indexes == expected_action_indices), "Action token indices mismatch"

        # D. Check specific MSE Loss Index Values (Sample 0)
        # Verify exact indices correspond to V* and A*

        # Define ranges for V* (Noisy Vision) and A* (Noisy Action)
        v_star_indices = torch.arange(
            vision_indices_start + num_clean_vision_tokens, vision_indices_end
        )  # [num_vision_tokens-num_clean_vision_tokens]
        a_star_indices = expected_action_indices  # All actions

        if first_mode == "forward_dynamics":
            # Expect V* only (vision noisy, action clean)
            expected_vision_loss_indices = v_star_indices
            sample_0_vision_loss_len = len(expected_vision_loss_indices)
            actual_vision_loss_indices = packed_data.vision.mse_loss_indexes[0:sample_0_vision_loss_len]
            assert torch.all(actual_vision_loss_indices == expected_vision_loss_indices), (
                "Forward Dynamics vision loss indices mismatch"
            )

        elif first_mode == "inverse_dynamics":
            # Expect A* only (action noisy, vision clean)
            expected_action_loss_indices = a_star_indices
            sample_0_action_loss_len = len(expected_action_loss_indices)
            actual_action_loss_indices = packed_data.action.mse_loss_indexes[0:sample_0_action_loss_len]
            assert torch.all(actual_action_loss_indices == expected_action_loss_indices), (
                "Inverse Dynamics action loss indices mismatch"
            )

        elif first_mode == "wam":
            # Expect V* and A* (both noisy)
            expected_vision_loss_indices = v_star_indices
            sample_0_vision_loss_len = len(expected_vision_loss_indices)
            actual_vision_loss_indices = packed_data.vision.mse_loss_indexes[0:sample_0_vision_loss_len]
            assert torch.all(actual_vision_loss_indices == expected_vision_loss_indices), (
                "Policy vision loss indices mismatch"
            )

            expected_action_loss_indices = a_star_indices
            sample_0_action_loss_len = len(expected_action_loss_indices)
            actual_action_loss_indices = packed_data.action.mse_loss_indexes[0:sample_0_action_loss_len]
            assert torch.all(actual_action_loss_indices == expected_action_loss_indices), (
                "Policy action loss indices mismatch"
            )

        # E. Check Position IDs
        pos_ids: torch.Tensor = packed_data.position_ids  # [3,N]
        assert pos_ids.shape[0] == 3, f"Expected mRoPE position IDs with shape (3,N), got {pos_ids.shape}"
        sample_0_pos_ids_text = pos_ids[:, 0:len_text_section]  # [3,len_text_section]
        expected_text_pos_ids = torch.arange(len_text_section).expand(3, -1)  # [3,len_text_section]
        assert torch.all(sample_0_pos_ids_text == expected_text_pos_ids), "Text Position IDs mismatch"

        sample_0_pos_ids_vision = pos_ids[
            :, len_text_section : len_text_section + len_vision_section
        ]  # [3,len_vision_section]

        eos_position_id = cfg.text_length
        vision_start_position_id = eos_position_id + 2

        expected_vision_temporal_ids = torch.cat(
            [
                torch.tensor([eos_position_id + 1], dtype=torch.long),
                torch.arange(
                    vision_start_position_id,
                    vision_start_position_id + cfg.latent_t,
                    dtype=torch.long,
                ).repeat_interleave(cfg.patch_h * cfg.patch_w),
            ]
        )  # [len_vision_section]

        assert torch.all(sample_0_pos_ids_vision[0] == expected_vision_temporal_ids), (
            f"Vision temporal Position IDs mismatch. Expected {expected_vision_temporal_ids} "
            f"but got {sample_0_pos_ids_vision[0]}"
        )

        # Verify Action part.
        sample_0_pos_ids_action = pos_ids[
            :, len_text_section + len_vision_section : len_text_section + len_vision_section + len_action_section
        ]  # [3,len_action_section]

        expected_action_temporal_ids = torch.arange(
            vision_start_position_id + 1,
            vision_start_position_id + 1 + len_action_section,
            dtype=torch.long,
        )  # [len_action_section]
        assert torch.all(sample_0_pos_ids_action[0] == expected_action_temporal_ids), (
            f"Action temporal Position IDs mismatch. Expected {expected_action_temporal_ids}"
        )

        # F. Check CE Loss Indexes (Sample 0)
        sample_0_text_indexes = packed_data.text_indexes[0 : cfg.text_length]
        sample_0_ce_indexes = packed_data.ce_loss_indexes[0 : cfg.text_length]

        assert torch.all(sample_0_text_indexes == sample_0_ce_indexes), "CE Loss indices mismatch"

        # G. Check Noisy Token Indexes
        # Verify correctness of noisy token indices relative to their respective streams (Vision, Action)

        # Calculate expected accumulated counts
        current_vision_acc = 0
        current_action_acc = 0

        expected_noisy_vision_indices = []
        expected_noisy_action_indices = []

        for i, mode in enumerate(list_of_modes):
            # Vision: only frames 1+ are noisy (indices from clean+1 onwards)
            if mode in ["forward_dynamics", "wam"]:
                start = current_vision_acc + num_clean_vision_tokens
                end = current_vision_acc + num_vision_tokens
                expected_noisy_vision_indices.extend(list(range(start, end)))

            if mode in ["inverse_dynamics", "wam"]:
                # Indices for this sample: [start, start + total)
                start = current_action_acc
                end = current_action_acc + num_action_tokens
                expected_noisy_action_indices.extend(list(range(start, end)))

            current_vision_acc += num_vision_tokens
            current_action_acc += num_action_tokens

        expected_noisy_vision_indices = torch.tensor(
            expected_noisy_vision_indices, dtype=torch.long
        )  # [expected_noisy_vision_len]
        expected_noisy_action_indices = torch.tensor(
            expected_noisy_action_indices, dtype=torch.long
        )  # [expected_noisy_action_len]


"""
pytest -v -s projects/cosmos3/cosmos3/unit_tests/test_sequence_packing.py::test_action_attention_mask_dummy_visualization_and_correctness
"""


@pytest.mark.L0
def test_action_attention_mask_dummy_visualization_and_correctness() -> None:
    """Visualize + validate the packed attention mask semantics for Action packing.

    Expected structure per sample (see `projects/cosmos3/cosmos3/docs/action/sequence_packing.md`):
    - Split 0 ("causal"): text tokens + <EOS> + <BOV> is causal *within the split* and cannot attend to later splits.
    - Split 1 ("full"): vision/action tokens can attend to all tokens in the sample and to each other (bidirectional within split).
    - No attention is allowed across samples in the packed sequence.
    """
    cfg = DEFAULT_CONFIG
    device = "cpu"
    batch_size = cfg.batch_size

    list_of_modes = ["forward_dynamics", "inverse_dynamics"]

    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        special_tokens,
    ) = _create_pack_input_sequence_args_action(cfg, device, list_of_modes=list_of_modes)

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
    )

    actual_len = int(packed.sequence_length)

    # This is the `attention_mask` that `cosmos3_action_network.py` constructs for "two_way".
    # We use it here to validate trimming behavior and split structure.
    split_info = SplitInfo(
        split_lens=[int(x) for x in packed.split_lens],
        attn_modes=[str(x) for x in packed.attn_modes],
        sample_lens=[int(x) for x in packed.sample_lens],
        actual_len=actual_len,
    )
    assert len(split_info.sample_lens) == batch_size
    assert len(split_info.split_lens) == 2 * batch_size
    assert split_info.attn_modes == ["causal", "full"] * batch_size
    assert sum(split_info.sample_lens) == actual_len
    assert sum(split_info.split_lens) == actual_len

    # Build the dense mask from per-sample split definitions.
    dense_mask = torch.zeros((actual_len, actual_len), dtype=torch.bool, device=device)  # [actual_len,actual_len]
    sample_offset = 0
    row_breaks: list[int] = []
    col_breaks: list[int] = []
    expected_allowed_count = 0
    for i in range(batch_size):
        text_len = int(split_info.split_lens[2 * i])
        full_len = int(split_info.split_lens[2 * i + 1])
        sample_len = text_len + full_len

        per_sample_float = prepare_attention_mask_per_sample([text_len, full_len], ["causal", "full"], device=device)
        per_sample_bool = torch.isfinite(per_sample_float)
        per_sample_expected = torch.zeros(
            (sample_len, sample_len), dtype=torch.bool, device=device
        )  # [sample_len,sample_len]
        per_sample_expected[:text_len, :text_len] = torch.ones(
            (text_len, text_len), dtype=torch.bool, device=device
        ).tril()  # [text_len,text_len]
        per_sample_expected[text_len:, :] = True
        assert torch.equal(per_sample_bool, per_sample_expected), (
            f"Per-sample attention mask mismatch for sample {i}: "
            f"{_format_bool_mask(per_sample_bool.cpu(), row_breaks=[text_len], col_breaks=[text_len])}"
        )
        expected_allowed_count += int(per_sample_expected.sum().item())
        dense_mask[
            sample_offset : sample_offset + sample_len,
            sample_offset : sample_offset + sample_len,
        ] = per_sample_bool

        # For visualization: break at sample boundary and at split boundary.
        row_breaks.append(sample_offset)
        col_breaks.append(sample_offset)
        row_breaks.append(sample_offset + text_len)
        col_breaks.append(sample_offset + text_len)

        sample_offset += sample_len

    assert sample_offset == actual_len

    # Optional visualization (shows up with `pytest -s`).
    print("\nDense attention mask (1=allow, 0=block). '|' separators show sample/split boundaries:\n")
    print(_format_bool_mask(dense_mask.cpu(), row_breaks=row_breaks, col_breaks=col_breaks))

    # Core correctness check.
    assert dense_mask.shape == (actual_len, actual_len), "Attention mask does not match expected shape"
    assert int(dense_mask.sum().item()) == expected_allowed_count, (
        "Attention mask should not allow cross-sample attention"
    )


# =============================================================================
# Unified 3D mRoPE position ID tests
# =============================================================================

"""
pytest -v -s projects/cosmos3/cosmos3/unit_tests/test_sequence_packing.py::test_mrope_position_ids_spatial_reset_true
pytest -v -s projects/cosmos3/cosmos3/unit_tests/test_sequence_packing.py::test_mrope_position_ids_spatial_reset_false
"""


def _run_mrope_packing(
    cfg: PackingTestConfig,
    reset_spatial_ids: bool = True,
    enable_fps_modulation: bool = False,
    fps: float = 16.0,
    base_fps: float = 24.0,
):
    """Helper: pack a forward_dynamics batch with unified_3d_mrope and return packed data + dimensions.

    Args:
        cfg: Test configuration controlling data dimensions and batch size.
        reset_spatial_ids: Whether spatial (H, W) indices reset to 0 per segment.
        enable_fps_modulation: If True, attach FPS metadata and enable FPS-scaled temporal IDs.
        fps: Frames per second for both vision and action (used when enable_fps_modulation=True).
        base_fps: Base FPS for normalization (used when enable_fps_modulation=True).
    """
    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        input_timesteps,
        special_tokens,
    ) = _create_pack_input_sequence_args_action(cfg, "cpu", list_of_modes=["forward_dynamics"] * cfg.batch_size)

    if enable_fps_modulation:
        gen_data_clean.fps_vision = torch.tensor([fps] * cfg.batch_size)  # [B]
        gen_data_clean.fps_action = torch.tensor([fps] * cfg.batch_size)  # [B]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=reset_spatial_ids,
        enable_fps_modulation=enable_fps_modulation,
        base_fps=base_fps,
        temporal_compression_factor=cfg.vae_temporal_downsample,
    )

    return packed, cfg.len_text, cfg.num_vision_tokens, cfg.num_action_tokens


@pytest.mark.L0
def test_mrope_position_ids_spatial_reset_true():
    """Test unified_3d_mrope with reset_spatial_ids=True (spatial indices start at 0 per segment).

    Uses forward_dynamics mode to exercise all three segments:
    - Text (4 tokens): all 3 axes share identical monotonic IDs [0, 1, 2, 3]
    - Vision (12 tokens): 3D grid (T=3, H=2, W=2), spatial indices reset to 0
    - Action (2 tokens): 1x1 spatial grid with start_frame_offset=1

    Expected layout for Sample 0 (temporal_offset resets to 0 per sample):

        Text:   t0  t1  EOS BOV
        T-axis: 0   1   2   3
        H-axis: 0   1   2   3
        W-axis: 0   1   2   3

        Vision (temporal_offset=4, T=3, H=2, W=2, spatial reset=True):
        Token:  v0  v1  v2  v3  v4  v5  v6  v7  v8  v9  v10 v11
        T-axis: 4   4   4   4   5   5   5   5   6   6   6   6
        H-axis: 0   0   1   1   0   0   1   1   0   0   1   1
        W-axis: 0   1   0   1   0   1   0   1   0   1   0   1

        Action (temporal_offset=4, start_frame_offset=1, H=1, W=1, spatial reset=True):
        Token:  a0  a1
        T-axis: 5   6
        H-axis: 0   0
        W-axis: 0   0
    """
    packed, len_text, num_vision, num_action = _run_mrope_packing(DEFAULT_CONFIG, reset_spatial_ids=True)

    # --- 1. Shape and dtype checks ---
    assert isinstance(packed.position_ids, torch.Tensor)
    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert pos_ids.ndim == 2, f"Expected 2D position_ids, got {pos_ids.ndim}D"
    assert pos_ids.shape == (3, packed.sequence_length), (
        f"Expected shape (3, {packed.sequence_length}), got {pos_ids.shape}"
    )
    assert pos_ids.dtype == torch.long, f"Expected dtype torch.long (no FPS modulation), got {pos_ids.dtype}"

    # --- 2. Verify Sample 0: Text segment ---
    # All 3 rows identical: [0, 1, 2, 3]
    text_pos = pos_ids[:, :len_text]  # [3,len_text]
    expected_text = torch.arange(len_text, dtype=torch.long).unsqueeze(0).expand(3, -1)  # [3,len_text]
    assert torch.equal(text_pos, expected_text), (
        f"Text position IDs mismatch.\nExpected:\n{expected_text}\nGot:\n{text_pos}"
    )

    # --- 3. Verify Sample 0: Vision segment ---
    # 3D grid (T=3, H=2, W=2) flattened T-major, temporal_offset=4
    # With reset_spatial_ids=True: H and W start at 0
    vision_start = len_text
    vision_pos = pos_ids[:, vision_start : vision_start + num_vision]  # [3,num_vision]

    expected_vision_t = torch.tensor([4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6], dtype=torch.long)  # [num_vision]
    expected_vision_h = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=torch.long)  # [num_vision]
    expected_vision_w = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)  # [num_vision]

    assert torch.equal(vision_pos[0], expected_vision_t), (
        f"Vision temporal IDs mismatch.\nExpected: {expected_vision_t}\nGot: {vision_pos[0]}"
    )
    assert torch.equal(vision_pos[1], expected_vision_h), (
        f"Vision height IDs mismatch.\nExpected: {expected_vision_h}\nGot: {vision_pos[1]}"
    )
    assert torch.equal(vision_pos[2], expected_vision_w), (
        f"Vision width IDs mismatch.\nExpected: {expected_vision_w}\nGot: {vision_pos[2]}"
    )

    # --- 4. Verify Sample 0: Action segment ---
    # 1x1 spatial grid, start_frame_offset=1, temporal_offset=4 (same as vision start)
    # Temporal: [4+0+1, 4+1+1] = [5, 6]
    # With reset_spatial_ids=True: H and W are 0
    action_start = vision_start + num_vision
    action_pos = pos_ids[:, action_start : action_start + num_action]  # [3,num_action]

    expected_action_t = torch.tensor([5, 6], dtype=torch.long)  # [num_action]
    expected_action_h = torch.tensor([0, 0], dtype=torch.long)  # [num_action]
    expected_action_w = torch.tensor([0, 0], dtype=torch.long)  # [num_action]

    assert torch.equal(action_pos[0], expected_action_t), (
        f"Action temporal IDs mismatch.\nExpected: {expected_action_t}\nGot: {action_pos[0]}"
    )
    assert torch.equal(action_pos[1], expected_action_h), (
        f"Action height IDs mismatch.\nExpected: {expected_action_h}\nGot: {action_pos[1]}"
    )
    assert torch.equal(action_pos[2], expected_action_w), (
        f"Action width IDs mismatch.\nExpected: {expected_action_w}\nGot: {action_pos[2]}"
    )

    # --- 5. Verify Sample 1 resets temporal offset to 0 ---
    sample1_start = len_text + num_vision + num_action  # 4 + 12 + 2 = 18
    sample1_text_pos = pos_ids[:, sample1_start : sample1_start + len_text]  # [3,len_text]
    expected_sample1_text = torch.arange(len_text, dtype=torch.long).unsqueeze(0).expand(3, -1)  # [3,len_text]
    assert torch.equal(sample1_text_pos, expected_sample1_text), (
        f"Sample 1 text should reset temporal offset to 0.\n"
        f"Expected:\n{expected_sample1_text}\nGot:\n{sample1_text_pos}"
    )


@pytest.mark.L0
def test_mrope_position_ids_spatial_reset_false():
    """Test unified_3d_mrope with reset_spatial_ids=False (Qwen2VL-style: spatial offset by temporal_offset).

    With reset_spatial_ids=False, the height and width axes are offset by the temporal_offset
    at the start of the vision/action segment. This is the Qwen2VL behavior where all axes
    share a common offset.

    Expected layout for Sample 0:

        Text:   t0  t1  EOS BOV
        T-axis: 0   1   2   3
        H-axis: 0   1   2   3
        W-axis: 0   1   2   3

        Vision (temporal_offset=4, T=3, H=2, W=2, spatial reset=False):
        Token:  v0  v1  v2  v3  v4  v5  v6  v7  v8  v9  v10 v11
        T-axis: 4   4   4   4   5   5   5   5   6   6   6   6
        H-axis: 4   4   5   5   4   4   5   5   4   4   5   5    <- offset by 4
        W-axis: 4   5   4   5   4   5   4   5   4   5   4   5    <- offset by 4

        Action (temporal_offset=4, start_frame_offset=1, H=1, W=1, spatial reset=False):
        Token:  a0  a1
        T-axis: 5   6
        H-axis: 4   4    <- offset by 4
        W-axis: 4   4    <- offset by 4
    """
    packed, len_text, num_vision, num_action = _run_mrope_packing(DEFAULT_CONFIG, reset_spatial_ids=False)

    # --- 1. Shape and dtype checks ---
    assert isinstance(packed.position_ids, torch.Tensor)
    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert pos_ids.ndim == 2, f"Expected 2D position_ids, got {pos_ids.ndim}D"
    assert pos_ids.shape == (3, packed.sequence_length), (
        f"Expected shape (3, {packed.sequence_length}), got {pos_ids.shape}"
    )

    # --- 2. Verify Sample 0: Text segment (same regardless of spatial reset) ---
    text_pos = pos_ids[:, :len_text]  # [3,len_text]
    expected_text = torch.arange(len_text, dtype=torch.long).unsqueeze(0).expand(3, -1)  # [3,len_text]
    assert torch.equal(text_pos, expected_text), (
        f"Text position IDs mismatch.\nExpected:\n{expected_text}\nGot:\n{text_pos}"
    )

    # --- 3. Verify Sample 0: Vision segment ---
    # With reset_spatial_ids=False: H and W are offset by temporal_offset=4
    vision_start = len_text
    vision_pos = pos_ids[:, vision_start : vision_start + num_vision]  # [3,num_vision]

    # Temporal axis: same as reset=True (temporal is always offset)
    expected_vision_t = torch.tensor([4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6], dtype=torch.long)  # [num_vision]
    # Height axis: base [0,0,1,1,...] + spatial_offset=4
    expected_vision_h = torch.tensor([4, 4, 5, 5, 4, 4, 5, 5, 4, 4, 5, 5], dtype=torch.long)  # [num_vision]
    # Width axis: base [0,1,0,1,...] + spatial_offset=4
    expected_vision_w = torch.tensor([4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5], dtype=torch.long)  # [num_vision]

    assert torch.equal(vision_pos[0], expected_vision_t), (
        f"Vision temporal IDs mismatch.\nExpected: {expected_vision_t}\nGot: {vision_pos[0]}"
    )
    assert torch.equal(vision_pos[1], expected_vision_h), (
        f"Vision height IDs mismatch (spatial reset=False, should be offset by 4).\n"
        f"Expected: {expected_vision_h}\nGot: {vision_pos[1]}"
    )
    assert torch.equal(vision_pos[2], expected_vision_w), (
        f"Vision width IDs mismatch (spatial reset=False, should be offset by 4).\n"
        f"Expected: {expected_vision_w}\nGot: {vision_pos[2]}"
    )

    # --- 4. Verify Sample 0: Action segment ---
    # With reset_spatial_ids=False: H and W offset by temporal_offset=4
    action_start = vision_start + num_vision
    action_pos = pos_ids[:, action_start : action_start + num_action]  # [3,num_action]

    expected_action_t = torch.tensor([5, 6], dtype=torch.long)  # [num_action]
    expected_action_h = torch.tensor([4, 4], dtype=torch.long)  # [num_action]; offset by 4
    expected_action_w = torch.tensor([4, 4], dtype=torch.long)  # [num_action]; offset by 4

    assert torch.equal(action_pos[0], expected_action_t), (
        f"Action temporal IDs mismatch.\nExpected: {expected_action_t}\nGot: {action_pos[0]}"
    )
    assert torch.equal(action_pos[1], expected_action_h), (
        f"Action height IDs mismatch (spatial reset=False, should be offset by 4).\n"
        f"Expected: {expected_action_h}\nGot: {action_pos[1]}"
    )
    assert torch.equal(action_pos[2], expected_action_w), (
        f"Action width IDs mismatch (spatial reset=False, should be offset by 4).\n"
        f"Expected: {expected_action_w}\nGot: {action_pos[2]}"
    )


@pytest.mark.L0
def test_mrope_position_ids_fps_modulation():
    """Test unified_3d_mrope with FPS modulation for proper vision-action temporal alignment.

    Uses FPS_MROPE_CONFIG (num_video_frames=8, vae_temporal_downsample=4) so that:
    - latent_t = 1 + 8//4 = 3 vision latent frames
    - num_action_tokens = 8 (one per raw video frame)
    - num_vision_tokens = 3 * 2 * 2 = 12

    With fps=16, base_fps=24, temporal_compression_factor=4:
    - Vision tps = 16/4 = 4, base_tps = 24/4 = 6
      -> vision step = 1/tps * base_tps = 1.5 per latent frame
    - Action tps = 16/1 = 16, base_tps = 24/4 = 6 (base_temporal_compression_factor=4)
      -> action step = 1/tps * base_tps = 0.375 per token

    4:1 ratio: 4 action tokens span one vision latent frame.

    Expected layout for Sample 0:

        Text (float positions):
        Token:  t0   t1   EOS  BOV
        T-axis: 0    1    2    3
        H-axis: 0    1    2    3
        W-axis: 0    1    2    3

        Vision (temporal_offset=4.0, T=3, H=2, W=2, fps=16, tcf=4):
        scaled_t(i) = i / 4.0 * 6.0 + 4.0
        Token:  v0   v1   v2   v3   v4   v5   v6   v7   v8   v9   v10  v11
        T-axis: 4.0  4.0  4.0  4.0  5.5  5.5  5.5  5.5  7.0  7.0  7.0  7.0
        H-axis: 0    0    1    1    0    0    1    1    0    0    1    1
        W-axis: 0    1    0    1    0    1    0    1    0    1    0    1

        Action (temporal_offset=4.0, start_frame_offset=1, H=1, W=1, fps=16, tcf=1, base_tcf=4):
        scaled_t(i) = (i + 1) / 16.0 * 6.0 + 4.0
        Token:  a0     a1     a2     a3     a4     a5     a6     a7
        T-axis: 4.375  4.75   5.125  5.5    5.875  6.25   6.625  7.0
        H-axis: 0      0      0      0      0      0      0      0
        W-axis: 0      0      0      0      0      0      0      0
    """
    cfg = FPS_MROPE_CONFIG
    fps = 16.0
    base_fps = 24.0
    temporal_compression_factor = cfg.vae_temporal_downsample  # 4

    packed, len_text, num_vision, num_action = _run_mrope_packing(
        cfg,
        enable_fps_modulation=True,
        fps=fps,
        base_fps=base_fps,
    )

    # --- 1. Shape and dtype checks ---
    assert isinstance(packed.position_ids, torch.Tensor)
    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert pos_ids.ndim == 2, f"Expected 2D position_ids, got {pos_ids.ndim}D"
    assert pos_ids.shape == (3, packed.sequence_length), (
        f"Expected shape (3, {packed.sequence_length}), got {pos_ids.shape}"
    )
    assert pos_ids.dtype == torch.float32, f"Expected dtype torch.float32 (FPS modulation enabled), got {pos_ids.dtype}"

    # --- 2. Verify Sample 0: Text segment (float positions) ---
    text_pos = pos_ids[:, :len_text]  # [3,len_text]
    expected_text = torch.arange(len_text, dtype=torch.float32).unsqueeze(0).expand(3, -1)  # [3,len_text]
    assert torch.equal(text_pos, expected_text), (
        f"Text position IDs mismatch.\nExpected:\n{expected_text}\nGot:\n{text_pos}"
    )

    # --- 3. Verify Sample 0: Vision temporal axis ---
    # tps = fps/tcf = 16/4 = 4, base_tps = base_fps/tcf = 24/4 = 6
    # scaled_t(i) = i / 4.0 * 6.0 + 4.0 = i * 1.5 + 4.0
    vision_start = len_text
    vision_pos = pos_ids[:, vision_start : vision_start + num_vision]  # [3,num_vision]

    vision_tps = fps / temporal_compression_factor  # 4.0
    vision_base_tps = base_fps / temporal_compression_factor  # 6.0
    latent_t = cfg.latent_t  # 3
    expected_vision_t_per_frame = [
        float(i) / vision_tps * vision_base_tps + float(len_text) for i in range(latent_t)
    ]  # [4.0, 5.5, 7.0]
    spatial_per_frame = cfg.patch_h * cfg.patch_w  # 4
    expected_vision_t = torch.tensor(
        [t for t in expected_vision_t_per_frame for _ in range(spatial_per_frame)],
        dtype=torch.float32,
    )  # [num_vision] = [latent_t * patch_h * patch_w]
    assert torch.allclose(vision_pos[0], expected_vision_t), (
        f"Vision temporal IDs mismatch.\nExpected: {expected_vision_t}\nGot: {vision_pos[0]}"
    )

    expected_vision_h = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=torch.float32)  # [num_vision]
    expected_vision_w = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32)  # [num_vision]
    assert torch.equal(vision_pos[1], expected_vision_h), (
        f"Vision height IDs mismatch.\nExpected: {expected_vision_h}\nGot: {vision_pos[1]}"
    )
    assert torch.equal(vision_pos[2], expected_vision_w), (
        f"Vision width IDs mismatch.\nExpected: {expected_vision_w}\nGot: {vision_pos[2]}"
    )

    # --- 4. Verify Sample 0: Action temporal axis ---
    # tps = fps/1 = 16, base_tps = base_fps / base_tcf = 24/4 = 6
    # scaled_t(i) = (i + 1) / 16.0 * 6.0 + 4.0
    action_start = vision_start + num_vision
    action_pos = pos_ids[:, action_start : action_start + num_action]  # [3,num_action]

    action_tps = fps  # temporal_compression_factor=1 for action
    action_base_tps = base_fps / temporal_compression_factor  # base_tcf=4 -> 24/4 = 6
    expected_action_t = torch.tensor(
        [(i + 1) / action_tps * action_base_tps + float(len_text) for i in range(num_action)],
        dtype=torch.float32,
    )  # [num_action] = [num_video_frames]
    assert torch.allclose(action_pos[0], expected_action_t), (
        f"Action temporal IDs mismatch.\nExpected: {expected_action_t}\nGot: {action_pos[0]}"
    )

    # --- 5. Verify temporal step ratio: action advances 4x finer than vision ---
    vision_step = expected_vision_t_per_frame[1] - expected_vision_t_per_frame[0]  # 1.5
    action_step = expected_action_t[1].item() - expected_action_t[0].item()  # 0.375
    ratio = vision_step / action_step
    assert abs(ratio - temporal_compression_factor) < 1e-6, (
        f"Vision/action temporal step ratio should be {temporal_compression_factor}, got {ratio:.4f}. "
        f"vision_step={vision_step}, action_step={action_step}"
    )

    # --- 6. Verify alignment: action[3] aligns with vision frame 1, action[7] with vision frame 2 ---
    assert abs(expected_action_t[3].item() - expected_vision_t_per_frame[1]) < 1e-6, (
        f"action[3] should align with vision frame 1. "
        f"action[3]_t={expected_action_t[3].item()}, vision[1]_t={expected_vision_t_per_frame[1]}"
    )
    assert abs(expected_action_t[7].item() - expected_vision_t_per_frame[2]) < 1e-6, (
        f"action[7] should align with vision frame 2. "
        f"action[7]_t={expected_action_t[7].item()}, vision[2]_t={expected_vision_t_per_frame[2]}"
    )


def _run_sound_mrope_packing(
    *,
    base_fps: float = 24.0,
    sound_base_temporal_compression_factor: int | None = None,
) -> tuple[torch.Tensor, int, int, int]:
    input_text_indexes = [[10, 20]]
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_sound=True,
            condition_frame_indexes_vision=[],
            condition_frame_indexes_sound=[],
        )
    ]
    x0_tokens_vision = [torch.zeros(1, 16, 3, 2, 2)]  # [B,C,T,H,W]
    x0_tokens_sound = [torch.zeros(64, 4)]  # [C,T_sound]
    input_timesteps = torch.zeros(1, dtype=torch.float32)  # [B]
    fps_vision = torch.tensor([24.0], dtype=torch.float32)  # [B]
    fps_sound = torch.tensor([24.0], dtype=torch.float32)  # [B]

    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=x0_tokens_vision,
        x0_tokens_sound=x0_tokens_sound,
        fps_vision=fps_vision,
        fps_sound=fps_sound,
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=SPECIAL_TOKENS,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=base_fps,
        sound_base_temporal_compression_factor=sound_base_temporal_compression_factor,
        temporal_compression_factor=4,
    )

    assert isinstance(packed.position_ids, torch.Tensor)
    pos_ids = packed.position_ids  # [3,N]
    return pos_ids, 4, 12, 4


@pytest.mark.L0
def test_sound_mrope_base_tcf_none_preserves_base_fps_rate() -> None:
    pos_ids, len_text, num_vision, num_sound = _run_sound_mrope_packing(sound_base_temporal_compression_factor=None)
    sound_start = len_text + num_vision
    sound_t = pos_ids[0, sound_start : sound_start + num_sound]  # [N_sound]
    expected_sound_t = torch.tensor([4.0, 5.0, 6.0, 7.0], dtype=torch.float32)  # [N_sound]
    assert torch.allclose(sound_t, expected_sound_t)


@pytest.mark.L0
def test_sound_mrope_base_tcf_rescales_to_vision_base_tps() -> None:
    pos_ids, len_text, num_vision, num_sound = _run_sound_mrope_packing(sound_base_temporal_compression_factor=4)
    sound_start = len_text + num_vision
    sound_t = pos_ids[0, sound_start : sound_start + num_sound]  # [N_sound]
    expected_sound_t = torch.tensor([4.0, 4.25, 4.5, 4.75], dtype=torch.float32)  # [N_sound]
    assert torch.allclose(sound_t, expected_sound_t)


def _prepare_test_sequence_pack_fields(
    sample_lens: list[int],
    split_lens: list[int],
    attn_modes: list[str],
) -> dict[str, Any]:
    """Prepare CPU metadata fields for sequence-packing regression tests."""
    packed_und_token_indexes = torch.empty(0, dtype=torch.long)  # [0]
    return prepare_sequence_pack_metadata(
        sample_lens=sample_lens,
        split_lens=split_lens,
        attn_modes=attn_modes,
        packed_und_token_indexes=packed_und_token_indexes,
        device=torch.device("cpu"),
    ).as_sequence_pack_fields()


@pytest.mark.L0
def test_prepare_sequence_pack_metadata_no_causal_splits():
    """Regression test: metadata preparation must support layouts without causal entries.

    Bug: max(... if attn_modes[i] == "causal") raises ValueError on empty generator.
    AR no-text path (frame > start_frame) produces attn_modes=["full"] — zero causal splits.
    Fix: max(..., default=0).
    """
    # AR no-text: single "full" split, no "causal" split
    meta = _prepare_test_sequence_pack_fields(
        sample_lens=[394],
        split_lens=[394],
        attn_modes=["full"],
    )
    assert meta["max_causal_len"] == 0, "No causal splits → max_causal_len must be 0"
    assert meta["max_full_len"] == 394
    assert meta["_num_causal_tokens"] == 0
    assert meta["_num_full_tokens"] == 394

    # Normal path (with text): one "causal" + one "full" split — must still work
    meta2 = _prepare_test_sequence_pack_fields(
        sample_lens=[500],
        split_lens=[100, 400],
        attn_modes=["causal", "full"],
    )
    assert meta2["max_causal_len"] == 100
    assert meta2["max_full_len"] == 400

    # Batched no-text: 2 samples, each with 1 "full" split
    meta3 = _prepare_test_sequence_pack_fields(
        sample_lens=[200, 300],
        split_lens=[200, 300],
        attn_modes=["full", "full"],
    )
    assert meta3["max_causal_len"] == 0
    assert meta3["max_full_len"] == 300


def _build_explicit_vision_temporal_position_args(
    temporal_positions: torch.Tensor | None = None,
    fps: float | None = None,
) -> tuple[list[list[int]], list[SequencePlan], GenerationDataClean, torch.Tensor, dict[str, int]]:
    """Build a small one-sample vision-only pack with optional explicit temporal positions."""
    latent_t = 5
    x0_tokens_vision = [torch.randn(1, 16, latent_t, 2, 2)]  # [1,C,T,H,W]
    if temporal_positions is None:
        temporal_positions = torch.tensor([0.0, 0.75, 1.75, 2.75, 3.5], dtype=torch.float32)  # [T]
    fps_vision = torch.tensor([fps], dtype=torch.float32) if fps is not None else None  # [B] | None
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=x0_tokens_vision,
        temporal_positions_vision=[temporal_positions],
        fps_vision=fps_vision,
    )
    sequence_plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[])]
    input_text_indexes = [[1, 2]]
    input_timesteps = torch.tensor([0.5], dtype=torch.float32)  # [B]
    return input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, SPECIAL_TOKENS


@pytest.mark.L0
def test_mrope_explicit_vision_temporal_positions_without_fps_use_float_ids():
    """Explicit UniAE positions should be honored even when FPS modulation is disabled."""
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _build_explicit_vision_temporal_position_args()
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=True,
        enable_fps_modulation=False,
        temporal_compression_factor=4,
        vision_temporal_position_mode="uniae_source_right_edge",
    )

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert pos_ids.dtype == torch.float32
    len_text = 4
    tokens_per_frame = 4
    expected_t = torch.tensor(
        [4.0] * tokens_per_frame
        + [4.75] * tokens_per_frame
        + [5.75] * tokens_per_frame
        + [6.75] * tokens_per_frame
        + [7.5] * tokens_per_frame,
        dtype=torch.float32,
    )  # [T*H*W]
    vision_t = pos_ids[0, len_text : len_text + expected_t.shape[0]]  # [T*H*W]
    assert torch.allclose(vision_t, expected_t)

    eov_t = pos_ids[0, len_text + expected_t.shape[0]]
    assert eov_t.item() == 9.0


@pytest.mark.L0
def test_mrope_explicit_vision_temporal_positions_preserve_fps_scaling_formula():
    """Explicit coordinates should use source-frame-aware FPS scaling."""
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _build_explicit_vision_temporal_position_args(fps=12.0)
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        vision_temporal_position_mode="uniae_source_right_edge",
    )

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert pos_ids.dtype == torch.float32
    len_text = 4
    tokens_per_frame = 4
    expected_t = torch.tensor(
        [4.0] * tokens_per_frame
        + [5.5] * tokens_per_frame
        + [7.5] * tokens_per_frame
        + [9.5] * tokens_per_frame
        + [11.0] * tokens_per_frame,
        dtype=torch.float32,
    )  # [T*H*W]
    vision_t = pos_ids[0, len_text : len_text + expected_t.shape[0]]  # [T*H*W]
    assert torch.allclose(vision_t, expected_t)


@pytest.mark.L0
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mrope_explicit_vision_temporal_positions_accept_cuda_metadata_before_to_cuda():
    """Explicit temporal positions may arrive on CUDA, but position_ids are built on CPU."""
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _build_explicit_vision_temporal_position_args()
    )
    assert gen_data_clean.temporal_positions_vision is not None
    gen_data_clean.temporal_positions_vision = [
        gen_data_clean.temporal_positions_vision[0].to(device="cuda", dtype=torch.float32)
    ]  # list of [T]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        enable_fps_modulation=False,
        temporal_compression_factor=4,
        vision_temporal_position_mode="uniae_source_right_edge",
    )

    assert isinstance(packed.position_ids, torch.Tensor)
    assert packed.position_ids.device.type == "cpu"
    assert packed.position_ids.dtype == torch.float32


@pytest.mark.L0
def test_mrope_explicit_vision_temporal_positions_reject_ar_offset():
    """AR offsets use different source-frame units and are gated until wired."""
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _build_explicit_vision_temporal_position_args()
    )

    with pytest.raises(NotImplementedError, match="Autoregressive"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            temporal_compression_factor=4,
            vision_temporal_position_mode="uniae_source_right_edge",
            initial_mrope_temporal_offset=4,
        )


@pytest.mark.L0
def test_mrope_explicit_vision_temporal_positions_reject_temporal_causal_path():
    """Temporal-causal packing needs its own UniAE coordinate wiring."""
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _build_explicit_vision_temporal_position_args()
    )

    with pytest.raises(NotImplementedError, match="video_temporal_causal"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            temporal_compression_factor=4,
            vision_temporal_position_mode="uniae_source_right_edge",
            video_temporal_causal=True,
        )


@pytest.mark.L0
def test_mrope_explicit_vision_temporal_positions_reject_action_path():
    """Action and UniAE explicit vision coordinates need a shared alignment convention."""
    cfg = FPS_MROPE_CONFIG
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = (
        _create_pack_input_sequence_args_action(cfg, "cpu", list_of_modes=["forward_dynamics"] * cfg.batch_size)
    )
    gen_data_clean.temporal_positions_vision = [
        torch.arange(x0_tokens_i.shape[2], dtype=torch.float32) for x0_tokens_i in gen_data_clean.x0_tokens_vision
    ]

    with pytest.raises(NotImplementedError, match="Action packing"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            temporal_compression_factor=4,
            vision_temporal_position_mode="uniae_source_right_edge",
        )


# =============================================================================
# share_vision_temporal_positions: controlnet-style multi-item temporal alignment
# =============================================================================


def _build_multi_item_transfer_args(
    share_vision_temporal_positions: bool,
    latent_t: int = 3,
    patch_h: int = 2,
    patch_w: int = 2,
    latent_channels: int = 16,
    text_length: int = 2,
    enable_fps: bool = False,
    fps: float | list[float] = 24.0,
    batch_size: int = 1,
):
    """Build pack_input_sequence args for batch_size samples each with 2 vision items.

    Mirrors the transfer dataloader layout: num_vision_items_per_sample=[2,...] with
    item 0 = control, item 1 = target. fps_vision follows the production shape [B]
    (one entry per sample), not per flat vision item.
    """
    random.seed(0)
    input_text_indexes = [[random.randint(0, 10) for _ in range(text_length)] for _ in range(batch_size)]

    num_vis = 2
    x0_tokens_vision = [
        torch.randn(1, latent_channels, latent_t, patch_h, patch_w)  # [1,C,T,H,W]
        for _ in range(batch_size * num_vis)
    ]
    raw_state_vision = [torch.randn(3, 1, 1, 1) for _ in range(batch_size * num_vis)]

    if enable_fps:
        if isinstance(fps, list):
            assert len(fps) == batch_size, "per-sample fps list must have length batch_size"
            fps_tensor = torch.tensor(fps, dtype=torch.float32)
        else:
            fps_tensor = torch.tensor([fps] * batch_size, dtype=torch.float32)
    else:
        fps_tensor = None  # [B]

    gen_data_clean = GenerationDataClean(
        batch_size=batch_size,
        is_image_batch=False,
        raw_state_vision=raw_state_vision,
        x0_tokens_vision=x0_tokens_vision,
        num_vision_items_per_sample=[num_vis] * batch_size,
        fps_vision=fps_tensor,
    )

    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[],
            share_vision_temporal_positions=share_vision_temporal_positions,
        )
        for _ in range(batch_size)
    ]

    input_timesteps = torch.randn(batch_size, dtype=torch.float32)  # [B]

    return input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, SPECIAL_TOKENS


@pytest.mark.L0
def test_share_vision_temporal_positions_aligns_control_and_target_ids():
    """Controlnet transfer: when share_vision_temporal_positions=True, control and target
    items get IDENTICAL temporal mRoPE ids (frame-wise spatio-temporal alignment).

    Layout (text_length=2, latent_t=3, patch_h=patch_w=2):
        Text (4 tokens: t0, t1, EOS, BOV) -> mRoPE rows are [0,1,2,3] each axis.
        Item 0 (control) starts at temporal_offset=4. T-axis: [4,4,4,4, 5,5,5,5, 6,6,6,6].
        Item 1 (target) shares grid -> SAME T-axis as item 0.
    """
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=True)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=True,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=False,
        temporal_compression_factor=4,
    )

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert isinstance(pos_ids, torch.Tensor)

    len_text = 4  # 2 caption + EOS + BOV
    tokens_per_item = 3 * 2 * 2  # latent_t * patch_h * patch_w = 12
    item0_t = pos_ids[0, len_text : len_text + tokens_per_item]
    item1_t = pos_ids[0, len_text + tokens_per_item : len_text + 2 * tokens_per_item]

    expected_t = torch.tensor([4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6], dtype=torch.long)
    assert torch.equal(item0_t, expected_t), f"control item temporal ids wrong: {item0_t}"
    assert torch.equal(item1_t, expected_t), (
        f"target item temporal ids must equal control's under shared grid.\ncontrol: {item0_t}\ntarget:  {item1_t}"
    )

    # Spatial axes (H, W) reset within each item — verify items also match spatially.
    item0_h = pos_ids[1, len_text : len_text + tokens_per_item]
    item1_h = pos_ids[1, len_text + tokens_per_item : len_text + 2 * tokens_per_item]
    item0_w = pos_ids[2, len_text : len_text + tokens_per_item]
    item1_w = pos_ids[2, len_text + tokens_per_item : len_text + 2 * tokens_per_item]
    assert torch.equal(item0_h, item1_h)
    assert torch.equal(item0_w, item1_w)

    # EOV temporal id must equal max(item temporal ids) + 1 = 7 (single-clip semantics).
    eov_t = pos_ids[0, len_text + 2 * tokens_per_item]
    assert eov_t.item() == 7, f"EOV temporal id should be 7 (snapshot=4 + latent_t=3), got {eov_t.item()}"


@pytest.mark.L0
def test_vision_temporal_position_groups_preserve_ungrouped_high_water_mark():
    """An independent reference image must still advance the final temporal cursor.

    Source and target share group 0, while the reference is independent. The EOV
    token must follow the reference's temporal position rather than overlap it.
    """
    text_length = 2
    latent_channels = 16
    input_text_indexes = [[1, 2]]
    source = torch.randn(1, latent_channels, 3, 2, 2)
    reference = torch.randn(1, latent_channels, 1, 1, 1)
    target = torch.randn(1, latent_channels, 3, 2, 2)
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        raw_state_vision=[torch.randn(3, 1, 1, 1) for _ in range(3)],
        x0_tokens_vision=[source, reference, target],
        num_vision_items_per_sample=[3],
    )
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[],
            vision_temporal_position_groups=[0, None, 0],
        )
    ]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=True,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=False,
        temporal_compression_factor=4,
    )

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    len_text = text_length + 2  # caption + EOS + BOV
    source_tokens = 3 * 2 * 2
    reference_tokens = 1
    target_tokens = 3 * 2 * 2
    reference_t = pos_ids[0, len_text + source_tokens]
    target_t = pos_ids[
        0,
        len_text + source_tokens + reference_tokens : len_text + source_tokens + reference_tokens + target_tokens,
    ]
    eov_t = pos_ids[0, len_text + source_tokens + reference_tokens + target_tokens]

    assert reference_t.item() == 7
    assert torch.equal(target_t, torch.tensor([4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6]))
    assert eov_t.item() == 8


def _pack_lr_hr_sample(
    lr_latent: torch.Tensor,  # [1,C,T,h,w]
    hr_latent: torch.Tensor,  # [1,C,T,H,W]
    spatial_scales: list[tuple[float, float] | None] | None,
) -> PackedSequence:
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        raw_state_vision=[torch.randn(3, 1, 1, 1) for _ in range(2)],
        x0_tokens_vision=[lr_latent, hr_latent],
        num_vision_items_per_sample=[2],
    )
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[],
            share_vision_temporal_positions=True,
            vision_spatial_position_scales=spatial_scales,
        )
    ]
    return pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.full((1,), 0.5),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=True,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=False,
        temporal_compression_factor=4,
    )


@pytest.mark.L0
def test_scaled_lr_item_shares_hr_time_and_sits_on_hr_patch_centers():
    """A 2x-smaller clean LR item packs at its own size on the HR target's grid.

    It shares the HR item's temporal IDs, its spatial IDs land on the HR patch coordinate of
    each LR patch center, and only the HR tokens are supervised.
    """
    latent_t = 3
    lr_latent = torch.randn(1, 16, latent_t, 2, 3)  # [1,C,T,h,w]
    hr_latent = torch.randn(1, 16, latent_t, 4, 6)  # [1,C,T,H,W]

    packed = _pack_lr_hr_sample(lr_latent, hr_latent, [(2.0, 2.0), None])

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    len_text = 2 + 2  # caption + EOS + BOV
    lr_tokens = latent_t * 2 * 3
    hr_tokens = latent_t * 4 * 6
    lr_ids = pos_ids[:, len_text : len_text + lr_tokens].reshape(3, latent_t, 2, 3)  # [3,T,h,w]
    hr_ids = pos_ids[:, len_text + lr_tokens : len_text + lr_tokens + hr_tokens].reshape(3, latent_t, 4, 6)
    assert torch.equal(lr_ids[0, :, 0, 0], hr_ids[0, :, 0, 0])
    assert torch.equal(lr_ids[1, 0, :, 0], torch.tensor([0.5, 2.5]))
    assert torch.equal(lr_ids[2, 0, 0, :], torch.tensor([0.5, 2.5, 4.5]))
    assert torch.equal(hr_ids[1, 0, :, 0], torch.arange(4, dtype=hr_ids.dtype))
    assert torch.equal(hr_ids[2, 0, 0, :], torch.arange(6, dtype=hr_ids.dtype))
    assert packed.vision is not None
    lr_mask, hr_mask = packed.vision.condition_mask  # [T,1,1] each
    assert torch.equal(lr_mask, torch.ones_like(lr_mask))
    assert torch.equal(hr_mask, torch.zeros_like(hr_mask))
    supervised = set(packed.vision.mse_loss_indexes.tolist())
    assert supervised == set(range(len_text + lr_tokens, len_text + lr_tokens + hr_tokens))


@pytest.mark.L0
def test_scaled_lr_item_supports_non_integer_scales():
    """A 720-to-1080 LR covers 1.5 HR patches per LR patch on one axis."""
    lr_latent = torch.randn(1, 16, 1, 2, 2)  # [1,C,T,h,w]
    hr_latent = torch.randn(1, 16, 1, 3, 3)  # [1,C,T,H,W]

    packed = _pack_lr_hr_sample(lr_latent, hr_latent, [(1.5, 1.5), None])

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    lr_ids = pos_ids[:, 4 : 4 + 4].reshape(3, 1, 2, 2)  # [3,T,h,w]
    assert torch.allclose(lr_ids[1, 0, :, 0], torch.tensor([0.25, 1.75]))
    assert torch.allclose(lr_ids[2, 0, 0, :], torch.tensor([0.25, 1.75]))


@pytest.mark.L0
def test_shared_temporal_grid_without_spatial_scales_still_requires_equal_grids():
    with pytest.raises(AssertionError, match="equal spatial grid"):
        _pack_lr_hr_sample(torch.randn(1, 16, 1, 2, 3), torch.randn(1, 16, 1, 4, 6), None)


@pytest.mark.L0
def test_spatial_scales_require_one_entry_per_vision_item():
    with pytest.raises(ValueError, match="one entry per vision item"):
        _pack_lr_hr_sample(torch.randn(1, 16, 1, 2, 3), torch.randn(1, 16, 1, 4, 6), [(2.0, 2.0)])


@pytest.mark.L0
def test_share_vision_temporal_positions_disabled_preserves_offset():
    """Without the flag (default / image-edit semantics), item 1 temporal ids are
    shifted by latent_t relative to item 0 — preserves prior behavior for
    chronoedit and other multi-item dataloaders."""
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=False)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=True,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=False,
        temporal_compression_factor=4,
    )

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    len_text = 4
    tokens_per_item = 3 * 2 * 2
    item0_t = pos_ids[0, len_text : len_text + tokens_per_item]
    item1_t = pos_ids[0, len_text + tokens_per_item : len_text + 2 * tokens_per_item]

    expected_item0_t = torch.tensor([4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6], dtype=torch.long)
    expected_item1_t = expected_item0_t + 3  # latent_t=3
    assert torch.equal(item0_t, expected_item0_t), f"item 0 wrong: {item0_t}"
    assert torch.equal(item1_t, expected_item1_t), f"item 1 must be offset by latent_t: {item1_t}"

    # EOV temporal id with non-shared grid: snapshot + 2 * latent_t = 4 + 6 = 10.
    eov_t = pos_ids[0, len_text + 2 * tokens_per_item]
    assert eov_t.item() == 10, f"EOV should be 10 under non-shared grid, got {eov_t.item()}"


@pytest.mark.L0
def test_share_vision_temporal_positions_fps_modulation_aligns_floats():
    """Same alignment guarantee under FPS-modulated float position IDs (transfer
    config uses enable_fps_modulation=True)."""
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=True, enable_fps=True, fps=24.0)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
    )

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert pos_ids.dtype == torch.float32
    len_text = 4
    tokens_per_item = 3 * 2 * 2
    item0_t = pos_ids[0, len_text : len_text + tokens_per_item]
    item1_t = pos_ids[0, len_text + tokens_per_item : len_text + 2 * tokens_per_item]
    assert torch.allclose(item0_t, item1_t), (
        f"FPS-modulated float temporal ids must match across items.\nitem0: {item0_t}\nitem1: {item1_t}"
    )


@pytest.mark.L0
def test_share_vision_temporal_positions_rejects_mismatched_explicit_positions():
    """Shared-grid mode must not silently reuse temporal coordinates from a mismatched item."""
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=True)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    gen_data_clean.temporal_positions_vision = [
        torch.tensor([0.0, 0.75, 1.75], dtype=torch.float32),  # [T]
        torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32),  # [T]
    ]

    with pytest.raises(AssertionError, match="equal explicit temporal positions"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            unified_3d_mrope_reset_spatial_ids=True,
            temporal_compression_factor=4,
            vision_temporal_position_mode="uniae_source_right_edge",
        )


@pytest.mark.L0
def test_share_vision_temporal_positions_rejects_unequal_latent_t():
    """Sanity guard: shared-grid mode requires equal latent_t across items."""
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=True)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    # Corrupt item 1: different latent_t
    gen_data_clean.x0_tokens_vision[1] = torch.randn(1, 16, 4, 2, 2)  # [1,C,T=4,H,W]

    with pytest.raises(AssertionError, match="equal latent_t"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            unified_3d_mrope_reset_spatial_ids=True,
            temporal_compression_factor=4,
        )


@pytest.mark.L0
def test_share_vision_temporal_positions_rejects_unequal_spatial_grid():
    """Sanity guard: shared-grid requires equal spatial (H, W) across items."""
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=True)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    # Corrupt item 1: same latent_t but different spatial grid
    gen_data_clean.x0_tokens_vision[1] = torch.randn(1, 16, 3, 4, 4)  # [1,C,T,H=4,W=4]

    with pytest.raises(AssertionError, match="equal spatial grid"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            unified_3d_mrope_reset_spatial_ids=True,
            temporal_compression_factor=4,
        )


@pytest.mark.L0
def test_multi_item_fps_indexed_per_sample_not_per_flat_item():
    """Regression: fps_vision is shape [B] (per sample). With num_vision_items_per_sample=[2, 2]
    and a flat vision item index, the OLD packer would have read fps_vision[1] for sample 0
    item 1 (i.e. sample 1's fps) and corrupted RoPE FPS modulation. The fixed packer must
    read fps by sample_idx so all items in a sample see the same conditioning fps.

    This test uses two samples with DIFFERENT fps and asserts the float temporal IDs of
    sample 0 reflect sample-0 fps for both items.
    """
    args = _build_multi_item_transfer_args(
        share_vision_temporal_positions=True,
        enable_fps=True,
        fps=[24.0, 12.0],  # sample 0 = 24 fps, sample 1 = 12 fps
        batch_size=2,
    )
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args

    # Should not raise (fps assertion no longer fires when both items see sample-0 fps).
    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
    )

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    assert pos_ids.dtype == torch.float32
    len_text = 4
    tokens_per_item = 3 * 2 * 2

    # Sample 0: control + target, fps=24 -> tps=24/4=6, base_tps=24/4=6 -> step = 1.0
    s0_item0_t = pos_ids[0, len_text : len_text + tokens_per_item]
    s0_item1_t = pos_ids[0, len_text + tokens_per_item : len_text + 2 * tokens_per_item]
    expected_s0 = torch.tensor([4.0] * 4 + [5.0] * 4 + [6.0] * 4, dtype=torch.float32)  # offset=4 (text len), step=1.0
    assert torch.allclose(s0_item0_t, expected_s0), f"sample 0 item 0 t-ids wrong: {s0_item0_t}"
    assert torch.allclose(s0_item1_t, expected_s0), f"sample 0 item 1 must use sample-0 fps: {s0_item1_t}"

    # Sample 1: control + target, fps=12 -> tps=12/4=3, base_tps=24/4=6 -> step = 2.0
    sample1_start = len_text + 2 * tokens_per_item + len_text  # text + 2 items + sample 1 text
    s1_item0_t = pos_ids[0, sample1_start : sample1_start + tokens_per_item]
    s1_item1_t = pos_ids[0, sample1_start + tokens_per_item : sample1_start + 2 * tokens_per_item]
    expected_s1 = torch.tensor([4.0] * 4 + [6.0] * 4 + [8.0] * 4, dtype=torch.float32)  # offset=4 (text), step=2.0
    assert torch.allclose(s1_item0_t, expected_s1), f"sample 1 item 0 t-ids wrong: {s1_item0_t}"
    assert torch.allclose(s1_item1_t, expected_s1), f"sample 1 item 1 must use sample-1 fps: {s1_item1_t}"


def _pack_camera_only_sample(*, with_lidar_arguments: bool, with_radar_arguments: bool = False) -> torch.Tensor:
    """Pack a two-item camera sample and return its mRoPE position ids."""
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=False, enable_fps=True, fps=30.0)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    lidar_arguments = {"lidar_temporal_compression_factor": 1} if with_lidar_arguments else {}
    if with_radar_arguments:
        lidar_arguments["radar_temporal_compression_factor"] = 1

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=True,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        **lidar_arguments,
    )
    return packed.position_ids  # type: ignore[return-value]


@pytest.mark.L0
def test_camera_only_position_ids_unchanged_by_the_lidar_stream():
    """A camera recipe must not move once the LiDAR stream is wired into the packer.

    A model that owns a LiDAR VAE always supplies the LiDAR arguments, whatever the batch
    holds, so a camera-only sample has to reproduce the positions it had before the stream
    existed.
    """
    assert torch.equal(
        _pack_camera_only_sample(with_lidar_arguments=False),
        _pack_camera_only_sample(with_lidar_arguments=True),
    )


@pytest.mark.L0
def test_camera_only_position_ids_unchanged_by_the_radar_stream():
    """The same guarantee for radar: a model owning a radar VAE always supplies its arguments."""
    assert torch.equal(
        _pack_camera_only_sample(with_lidar_arguments=True),
        _pack_camera_only_sample(with_lidar_arguments=True, with_radar_arguments=True),
    )


def _joint_cam_lidar_data() -> tuple[GenerationDataClean, list[SequencePlan]]:
    """A joint sample: two camera items on the vision stream, two range clips on the LiDAR one."""
    latent_channels = 16
    camera_items = [torch.randn(1, latent_channels, 3, 2, 2) for _ in range(2)]  # each [1,C,T,H,W]
    lidar_items = [torch.randn(1, 128, 4, 1, 2) for _ in range(2)]  # each [1,C_lidar,T,H,W]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        raw_state_vision=[torch.randn(3, 1, 1, 1) for _ in range(2)],
        x0_tokens_vision=camera_items,
        num_vision_items_per_sample=[2],
        fps_vision=torch.tensor([30.0], dtype=torch.float32),
        raw_state_lidar=[torch.randn(1, 1, 4, 1, 2) for _ in range(2)],
        x0_tokens_lidar=lidar_items,
        num_lidar_items_per_sample=[2],
        fps_lidar=torch.tensor([10.0], dtype=torch.float32),
    )
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=True,
            condition_frame_indexes_vision=[],
            condition_frame_indexes_lidar=[],
            vision_temporal_position_groups=[0, 0],
        )
    ]
    return gen_data_clean, sequence_plans


def _pack_joint_cam_lidar_sample() -> PackedSequence:
    gen_data_clean, sequence_plans = _joint_cam_lidar_data()
    return pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
    )


@pytest.mark.L0
def test_lidar_items_advance_at_their_own_rate_on_one_time_axis():
    """A camera clip and the sweeps taken during it advance at their own real-time rates.

    Camera: 30 fps compressed 4x is one latent every 4/30 s; at base_fps=24 over base
    compression 4 the axis runs at 6 units/s, so 0.8 units per latent.
    LiDAR: 10 Hz compressed 1x is one sweep every 0.1 s, so 0.6 units per sweep.
    Both streams start at the sample's temporal origin, so the two rates describe one
    timeline, and the sweep stack outlasting the camera clip is legitimate rather than a
    shape error.
    """
    packed = _pack_joint_cam_lidar_sample()

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    len_text = 4  # caption + EOS + BOV
    camera_tokens = 2 * (3 * 2 * 2)
    lidar_tokens = 4 * 1 * 2
    camera_t = pos_ids[0, len_text : len_text + 3 * 2 * 2]
    lidar_t = pos_ids[0, len_text + camera_tokens : len_text + camera_tokens + lidar_tokens]

    expected_camera = torch.tensor([4.0] * 4 + [4.8] * 4 + [5.6] * 4, dtype=torch.float32)
    expected_lidar = torch.tensor([4.0] * 2 + [4.6] * 2 + [5.2] * 2 + [5.8] * 2, dtype=torch.float32)
    assert torch.allclose(camera_t, expected_camera), f"camera t-ids wrong: {camera_t}"
    assert torch.allclose(lidar_t, expected_lidar), f"lidar t-ids wrong: {lidar_t}"


@pytest.mark.L0
def test_joint_sample_generates_one_target_per_stream():
    """Each stream is [control, target], so each generates its last item and only that one."""
    packed = _pack_joint_cam_lidar_sample()

    # One [T,1,1] mask per item, clean frames marked 1.
    assert [bool(mask.all()) for mask in packed.vision.condition_mask] == [True, False]
    assert [bool(mask.all()) for mask in packed.lidar.condition_mask] == [True, False]
    assert packed.vision.mse_loss_indexes.numel() == 3 * 2 * 2
    assert packed.lidar.mse_loss_indexes.numel() == 4 * 1 * 2


@pytest.mark.L0
def test_lidar_tokens_are_packed_on_their_own_stream():
    """The LiDAR items must not land on the vision stream, whose VAE and heads differ."""
    packed = _pack_joint_cam_lidar_sample()

    assert len(packed.vision.token_shapes) == 2
    assert len(packed.lidar.token_shapes) == 2
    assert packed.num_lidar_items_per_sample == [2]
    # Each stream keeps its VAE's own latent width, which is why LiDAR needs heads of its own.
    assert {tokens.shape[1] for tokens in packed.vision.tokens} == {16}
    assert {tokens.shape[1] for tokens in packed.lidar.tokens} == {128}


@pytest.mark.L0
def test_camera_only_sample_leaves_the_pack_without_a_lidar_stream():
    """An untagged camera batch stays LiDAR-free, which is what keeps its mask unchanged."""
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=False, enable_fps=True, fps=30.0)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
    )

    assert packed.lidar is None
    assert packed.num_lidar_items_per_sample is None
    assert packed.radar is None
    assert packed.num_radar_items_per_sample is None


def _joint_cam_lidar_radar_data() -> tuple[GenerationDataClean, list[SequencePlan]]:
    """A sample carrying all three sensors: camera items, range clips and radar BEV scans."""
    gen_data_clean, _ = _joint_cam_lidar_data()
    # Radar shares LiDAR's 128-channel latent width but not its rate: scans are 1x in time,
    # so a radar item's latent_t is its scan count.
    gen_data_clean.raw_state_radar = [torch.randn(1, 1, 5, 2, 2) for _ in range(2)]
    gen_data_clean.x0_tokens_radar = [torch.randn(1, 128, 5, 2, 2) for _ in range(2)]
    gen_data_clean.num_radar_items_per_sample = [2]
    gen_data_clean.fps_radar = torch.tensor([20.0], dtype=torch.float32)
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=True,
            has_radar=True,
            condition_frame_indexes_vision=[],
            condition_frame_indexes_lidar=[],
            condition_frame_indexes_radar=[],
            vision_temporal_position_groups=[0, 0],
        )
    ]
    return gen_data_clean, sequence_plans


def _pack_joint_cam_lidar_radar_sample() -> PackedSequence:
    gen_data_clean, sequence_plans = _joint_cam_lidar_radar_data()
    return pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )


@pytest.mark.L0
def test_radar_tokens_are_packed_on_their_own_stream():
    """Radar must land on neither the vision nor the LiDAR stream: all three own their heads."""
    packed = _pack_joint_cam_lidar_radar_sample()

    assert len(packed.vision.token_shapes) == 2
    assert len(packed.lidar.token_shapes) == 2
    assert len(packed.radar.token_shapes) == 2
    assert packed.num_radar_items_per_sample == [2]
    assert {tokens.shape[1] for tokens in packed.radar.tokens} == {128}


@pytest.mark.L0
@pytest.mark.parametrize("rule", [None, False, True])
def test_the_sample_radar_caption_rule_reaches_every_radar_item(rule: bool | None) -> None:
    """``SequencePlan.radar_attends_captions`` is carried per radar item; None leaves the model's rule."""
    gen_data_clean, sequence_plans = _joint_cam_lidar_radar_data()
    sequence_plans[0].radar_attends_captions = rule
    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )

    assert packed.radar.attends_captions == [rule, rule]
    # The rule is radar's alone: the camera and LiDAR items carry none.
    assert set(packed.vision.attends_captions) == {None}
    assert set(packed.lidar.attends_captions) == {None}


@pytest.mark.L0
def test_radar_items_follow_the_lidar_items_in_the_packed_stream():
    """The multiview mask describes a sample as camera, then LiDAR, then radar items.

    The three streams must occupy disjoint, ordered index ranges for that description to
    hold, so a radar token may never be interleaved among the LiDAR ones.
    """
    packed = _pack_joint_cam_lidar_radar_sample()

    lidar_indexes = packed.lidar.sequence_indexes
    radar_indexes = packed.radar.sequence_indexes
    vision_indexes = packed.vision.sequence_indexes
    assert int(vision_indexes.max()) < int(lidar_indexes.min())
    assert int(lidar_indexes.max()) < int(radar_indexes.min())


@pytest.mark.L0
def test_radar_scans_advance_at_their_own_rate_on_the_shared_time_axis():
    """Radar cycles at ~20 Hz, so it steps half as far per scan as a 10 Hz sweep does.

    At base_fps=24 over base compression 4 the axis runs at 6 units/s, so a 1x-compressed
    20 Hz scan is 6/20 = 0.3 units. Radar starting at the sample's temporal origin, as
    LiDAR does, is what puts all three sensors on one timeline.
    """
    packed = _pack_joint_cam_lidar_radar_sample()

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    len_text = 4  # caption + EOS + BOV
    camera_tokens = 2 * (3 * 2 * 2)
    lidar_tokens = 2 * (4 * 1 * 2)
    radar_start = len_text + camera_tokens + lidar_tokens
    radar_t = pos_ids[0, radar_start : radar_start + 5 * 2 * 2]

    expected_radar = torch.tensor(
        [4.0] * 4 + [4.3] * 4 + [4.6] * 4 + [4.9] * 4 + [5.2] * 4,
        dtype=torch.float32,
    )
    assert torch.allclose(radar_t, expected_radar), f"radar t-ids wrong: {radar_t}"


# Measured times of the five scans in seconds from camera frame 0, off the 20 Hz grid by up to 17 ms.
_RADAR_SCAN_SECONDS = torch.tensor([0.0102, 0.0617, 0.1093, 0.1607, 0.2121], dtype=torch.float32)  # [T]


def _pack_joint_cam_lidar_radar_with_scan_seconds(**overrides) -> PackedSequence:
    gen_data_clean, sequence_plans = _joint_cam_lidar_radar_data()
    gen_data_clean.temporal_seconds_radar = [_RADAR_SCAN_SECONDS.clone(), _RADAR_SCAN_SECONDS.clone()]
    arguments = dict(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )
    return pack_input_sequence(**{**arguments, **overrides})


@pytest.mark.L0
def test_radar_scan_seconds_place_each_scan_at_its_measured_time():
    """With measured scan times the radar t-ids are those times on the shared axis, not index / 20 Hz.

    The axis runs at base_fps / 4 = 6 units/s from the vision start (4.0, after the caption), the same
    scale the camera latents are on, so a scan at t seconds sits at 4 + 6 t.
    """
    packed = _pack_joint_cam_lidar_radar_with_scan_seconds()

    pos_ids: torch.Tensor = packed.position_ids  # type: ignore[assignment]
    len_text = 4  # caption + EOS + BOV
    camera_tokens = 2 * (3 * 2 * 2)
    lidar_tokens = 2 * (4 * 1 * 2)
    radar_start = len_text + camera_tokens + lidar_tokens
    for item in range(2):
        item_start = radar_start + item * 5 * 2 * 2
        radar_t = pos_ids[0, item_start : item_start + 5 * 2 * 2]  # [T*H*W]
        expected = (4.0 + 6.0 * _RADAR_SCAN_SECONDS).repeat_interleave(2 * 2)  # [T*H*W]
        torch.testing.assert_close(radar_t, expected)
    # Camera latents keep their grid: latent j at 4 + j (4/30 s per latent at 6 units/s is 0.8 units).
    camera_t = pos_ids[0, len_text : len_text + 3 * 2 * 2]  # [T*H*W]
    torch.testing.assert_close(camera_t, torch.tensor([4.0] * 4 + [4.8] * 4 + [5.6] * 4))
    # The cross-view window reads the same times.
    assert len(packed.radar.frame_timestamps) == 2
    for seconds in packed.radar.frame_timestamps:
        torch.testing.assert_close(seconds, _RADAR_SCAN_SECONDS)
    assert packed.vision.frame_timestamps == [None, None]
    assert packed.lidar.frame_timestamps == [None, None]


@pytest.mark.L0
def test_radar_scan_seconds_leave_the_reference_positions_alone_when_absent():
    """No measured times: every stream reproduces the reference pack bit for bit."""
    reference = _pack_joint_cam_lidar_radar_sample()

    assert reference.radar.frame_timestamps == [None, None]
    gen_data_clean, sequence_plans = _joint_cam_lidar_radar_data()
    gen_data_clean.temporal_seconds_radar = None
    again = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )
    assert torch.equal(reference.position_ids, again.position_ids)


@pytest.mark.L0
def test_a_radar_item_without_scan_seconds_keeps_the_reference_placement():
    """A ``None`` row (an item the loader gave no measured times) packs exactly as an untimed item.

    Only the timed item moves to its measured times; the other keeps index / radar_fps in mRoPE and has no
    capture times for the cross-view window, bit for bit the reference pack's.
    """
    reference = _pack_joint_cam_lidar_radar_sample()
    timed = _pack_joint_cam_lidar_radar_with_scan_seconds()
    gen_data_clean, sequence_plans = _joint_cam_lidar_radar_data()
    gen_data_clean.temporal_seconds_radar = [_RADAR_SCAN_SECONDS.clone(), None]
    mixed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )

    len_text = 4  # caption + EOS + BOV
    radar_start = len_text + 2 * (3 * 2 * 2) + 2 * (4 * 1 * 2)
    item_len = 5 * 2 * 2
    first = slice(radar_start, radar_start + item_len)
    second = slice(radar_start + item_len, radar_start + 2 * item_len)
    torch.testing.assert_close(mixed.position_ids[..., first], timed.position_ids[..., first])
    torch.testing.assert_close(mixed.position_ids[..., second], reference.position_ids[..., second])
    torch.testing.assert_close(mixed.position_ids[..., :radar_start], reference.position_ids[..., :radar_start])
    torch.testing.assert_close(mixed.radar.frame_timestamps[0], _RADAR_SCAN_SECONDS)
    assert mixed.radar.frame_timestamps[1] is None


@pytest.mark.L0
def test_radar_scan_seconds_are_refused_off_the_seconds_axis():
    with pytest.raises(ValueError, match="requires enable_fps_modulation=True"):
        _pack_joint_cam_lidar_radar_with_scan_seconds(enable_fps_modulation=False)


@pytest.mark.L0
def test_radar_scan_seconds_must_cover_every_scan():
    gen_data_clean, sequence_plans = _joint_cam_lidar_radar_data()
    gen_data_clean.temporal_seconds_radar = [_RADAR_SCAN_SECONDS[:4], _RADAR_SCAN_SECONDS[:4]]
    with pytest.raises(ValueError, match="scan_seconds must have shape"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=[[1, 2]],
            gen_data_clean=gen_data_clean,
            input_timesteps=torch.randn(1),
            special_tokens=SPECIAL_TOKENS,
            include_end_of_generation_token=False,
            unified_3d_mrope_reset_spatial_ids=True,
            enable_fps_modulation=True,
            base_fps=24.0,
            temporal_compression_factor=4,
            lidar_temporal_compression_factor=1,
            radar_temporal_compression_factor=1,
        )


@pytest.mark.L0
def test_radar_stream_generates_only_its_target_item():
    """Radar is [map control, radar target], so only the trailing item is supervised."""
    packed = _pack_joint_cam_lidar_radar_sample()

    assert [bool(mask.all()) for mask in packed.radar.condition_mask] == [True, False]
    assert packed.radar.mse_loss_indexes.numel() == 5 * 2 * 2


@pytest.mark.L0
def test_is_item_generated_matches_what_the_packer_noises():
    """The decode path reads an item's role from this, so it must follow the packer's rule."""
    from cosmos_framework.data.sequence_packing.generator.packers import is_item_generated

    # Every item but the last is a clean control, whatever the stream's own indexes say.
    assert [is_item_generated([], item_idx=i, num_items=4, latent_t=3) for i in range(4)] == [
        False,
        False,
        False,
        True,
    ]
    # A target with a clean prefix is still generated; one clean throughout is not.
    assert is_item_generated([0], item_idx=1, num_items=2, latent_t=3)
    assert not is_item_generated([0, 1, 2], item_idx=1, num_items=2, latent_t=3)


def _pack_per_view_captions(captions: list[list[int]], view_ids: list[int]) -> PackedSequence:
    """Pack one text-only sample carrying one caption per camera view."""
    return pack_input_sequence(
        sequence_plans=[SequencePlan(has_text=True, text_view_ids=view_ids)],
        input_text_indexes=captions,
        gen_data_clean=GenerationDataClean(batch_size=1, is_image_batch=True),
        input_timesteps=torch.zeros(1, dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
    )


@pytest.mark.L0
def test_per_view_captions_share_one_causal_split() -> None:
    """N captions occupy the sample's single causal split, not N splits of their own.

    The causal and full streams have to keep equal split counts per sample; see
    ``PackedSequenceBuilder.pack_text_tokens_per_view``.
    """
    packed = _pack_per_view_captions([[3, 4], [5]], view_ids=[0, 1])

    # caption 0 is [3, 4, EOS] and caption 1 is [5, EOS]: 3 + 2 tokens in one causal split.
    assert packed.attn_modes == ["causal", "full"]
    assert packed.split_lens == [5, 0]
    assert packed.sample_lens == [5]
    assert torch.equal(
        packed.text_ids,
        torch.tensor([3, 4, SPECIAL_TOKENS["eos_token_id"], 5, SPECIAL_TOKENS["eos_token_id"]]),  # [5]
    )


@pytest.mark.L0
def test_per_view_captions_record_their_lengths_and_views() -> None:
    """The caption layout rides out on the pack for the runtime and the mask to read."""
    packed = _pack_per_view_captions([[3, 4], [5]], view_ids=[0, 1])

    assert packed.text_caption_lens == [[3, 2]]
    assert packed.text_caption_view_ids == [[0, 1]]


@pytest.mark.L0
def test_a_single_caption_records_itself_as_sample_level() -> None:
    """Without per-view captions the layout says "one caption, reachable from every view"."""
    packed = pack_input_sequence(
        sequence_plans=[SequencePlan(has_text=True)],
        input_text_indexes=[[3, 4]],
        gen_data_clean=GenerationDataClean(batch_size=1, is_image_batch=True),
        input_timesteps=torch.zeros(1, dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
    )

    assert packed.text_caption_lens == [[3]]
    assert packed.text_caption_view_ids == [[-1]], "-1 is the every-view value the mask reads"


@pytest.mark.L0
def test_per_view_captions_share_one_mrope_temporal_offset() -> None:
    """Each caption is laid on the same temporal grid, so vision does not shift with view count.

    Captions describe one instant of one rig from different cameras rather than a sequence, so
    the temporal cursor is rewound between them and advances once, past the longest.
    """
    packed = _pack_per_view_captions([[3, 4], [5]], view_ids=[0, 1])

    # position_ids is [3, N]; every axis of the text mRoPE ids is the same ramp.
    temporal = packed.position_ids[0]  # [5]
    assert torch.equal(temporal[:3], torch.tensor([0, 1, 2], dtype=temporal.dtype)), "caption 0 starts at 0"
    assert torch.equal(temporal[3:], torch.tensor([0, 1], dtype=temporal.dtype)), "caption 1 restarts at 0"


@pytest.mark.L0
def test_per_view_captions_supervise_every_caption() -> None:
    """Each caption keeps the CE bookkeeping the single-caption path gives one."""
    packed = _pack_per_view_captions([[3, 4], [5]], view_ids=[0, 1])

    eos = SPECIAL_TOKENS["eos_token_id"]
    # Caption 0 supervises positions 0-1 predicting [4, EOS]; caption 1 position 3 predicting EOS.
    assert torch.equal(packed.ce_loss_indexes, torch.tensor([0, 1, 3]))  # [3]
    assert torch.equal(packed.label_ids, torch.tensor([4, eos, eos]))  # [3]
    assert torch.equal(packed.ce_loss_weights, torch.ones(3))  # [3]


@pytest.mark.L0
def test_per_view_captions_reject_a_plan_declaring_more_captions_than_the_batch_carries() -> None:
    """The plan's view ids are the caption count, so the batch has to supply that many."""
    with pytest.raises(ValueError, match="declares 3 per-view captions"):
        _pack_per_view_captions([[3, 4], [5]], view_ids=[0, 1, 2])


@pytest.mark.L0
@pytest.mark.parametrize("enable_fps", [False, True])
def test_multiview_temporal_positions_align_local_camera_time(enable_fps: bool) -> None:
    """Corresponding camera-local frames receive the same temporal position."""
    args = _build_multi_item_transfer_args(
        share_vision_temporal_positions=True,
        latent_t=6,
        patch_h=1,
        patch_w=2,
        enable_fps=enable_fps,
    )
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    gen_data_clean.num_views_per_vision_item = [2, 2]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=True,
        temporal_compression_factor=4,
        enable_fps_modulation=enable_fps,
    )

    position_ids = packed.position_ids  # [3,N]
    assert isinstance(position_ids, torch.Tensor)
    text_len = 4
    tokens_per_item = 6 * 2
    control_t = position_ids[0, text_len : text_len + tokens_per_item]  # [V*T_view*W]
    target_t = position_ids[0, text_len + tokens_per_item : text_len + 2 * tokens_per_item]  # [V*T_view*W]
    expected_dtype = torch.float32 if enable_fps else torch.long
    expected_t = torch.tensor([4, 5, 6, 4, 5, 6], dtype=expected_dtype).repeat_interleave(2)  # [V*T_view*W]

    assert position_ids.dtype == expected_dtype
    torch.testing.assert_close(control_t, expected_t)
    torch.testing.assert_close(target_t, expected_t)
    assert position_ids[0, text_len + 2 * tokens_per_item].item() == 7


@pytest.mark.L0
def test_multiview_temporal_positions_are_always_aligned() -> None:
    """Camera-major views always reuse the same local temporal IDs."""
    args = _build_multi_item_transfer_args(
        share_vision_temporal_positions=True,
        latent_t=6,
        patch_h=1,
        patch_w=1,
    )
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    gen_data_clean.num_views_per_vision_item = [2, 2]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
        include_end_of_generation_token=True,
        temporal_compression_factor=4,
    )

    position_ids = packed.position_ids  # [3,N]
    assert isinstance(position_ids, torch.Tensor)
    text_len = 4
    tokens_per_item = 6
    control_t = position_ids[0, text_len : text_len + tokens_per_item]  # [V*T_view]
    target_t = position_ids[0, text_len + tokens_per_item : text_len + 2 * tokens_per_item]  # [V*T_view]
    expected_t = torch.tensor([4, 5, 6, 4, 5, 6], dtype=torch.long)  # [V*T_view]

    torch.testing.assert_close(control_t, expected_t)
    torch.testing.assert_close(target_t, expected_t)
    assert position_ids[0, text_len + 2 * tokens_per_item].item() == 7


@pytest.mark.L0
def test_multiview_temporal_positions_require_divisible_latent_time() -> None:
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=True, latent_t=5)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    gen_data_clean.num_views_per_vision_item = [2, 2]

    with pytest.raises(ValueError, match="latent_t divisible by num_views"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
        )


@pytest.mark.L0
def test_multiview_temporal_causal_packing_is_rejected() -> None:
    args = _build_multi_item_transfer_args(share_vision_temporal_positions=True, latent_t=6)
    input_text_indexes, sequence_plans, gen_data_clean, input_timesteps, special_tokens = args
    gen_data_clean.num_views_per_vision_item = [2, 2]

    with pytest.raises(NotImplementedError, match="multiview vision items"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=special_tokens,
            video_temporal_causal=True,
        )


@pytest.mark.L0
def test_sequence_packing_marks_repeated_timestep_inputs_as_single() -> None:
    """Multiple samples sharing one timestep scalar can use the embedding fast path."""
    (
        input_text_indexes,
        sequence_plans,
        gen_data_clean,
        _,
        special_tokens,
    ) = _create_pack_input_sequence_args_image(batch_size=2, device="cpu")
    input_timesteps = torch.full((2,), 0.25, dtype=torch.float32)  # [B]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=special_tokens,
    )

    assert uses_single_timestep(input_timesteps)
    assert packed.uses_single_timestep


@pytest.mark.L0
@pytest.mark.parametrize("condition_view_indexes", [[1, 1], [-1], [3]])
def test_expand_multiview_condition_view_indexes_validates_indexes(condition_view_indexes: list[int]) -> None:
    with pytest.raises(ValueError, match="condition_view_indexes_vision"):
        expand_multiview_condition_frame_indexes(
            [],
            condition_view_indexes_vision=condition_view_indexes,
            num_views=3,
            latent_t=6,
        )


@pytest.mark.L0
def test_multiview_condition_views_union_with_temporal_conditioning_at_pack_time() -> None:
    """Selected complete views and temporal prefixes share the existing condition mask."""
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
            condition_view_indexes_vision=[1],
        )
    ]
    vision_tokens = torch.zeros(1, 1, 6, 1, 1, dtype=torch.float32)  # [B,C,V*T,H,W]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision_tokens],
        num_views_per_vision_item=[3],
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[10]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.tensor([0.25], dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
    )

    assert packed.vision is not None
    expected_condition_mask = torch.tensor([[[1.0]], [[0.0]], [[1.0]], [[1.0]], [[1.0]], [[0.0]]])  # [T,1,1]
    assert torch.equal(packed.vision.condition_mask[0], expected_condition_mask)


@pytest.mark.L0
def test_transfer_view_completion_keeps_control_and_known_rgb_clean() -> None:
    """WSM control is fully clean while only selected target views suppress noise and loss."""
    sequence_plans = [SequencePlan(has_text=True, has_vision=True, condition_view_indexes_vision=[1])]
    vision_items = [
        torch.zeros(1, 1, 6, 1, 1, dtype=torch.float32),  # control [B,C,V*T,H,W]
        torch.ones(1, 1, 6, 1, 1, dtype=torch.float32),  # target [B,C,V*T,H,W]
    ]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=vision_items,
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[10]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.tensor([0.25], dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
    )

    assert packed.vision is not None
    expected_control_mask = torch.ones((6, 1, 1), dtype=torch.float32)  # [T_control,1,1]
    expected_target_mask = torch.tensor([[[0.0]], [[0.0]], [[1.0]], [[1.0]], [[0.0]], [[0.0]]])  # [T_target,1,1]
    assert len(packed.vision.condition_mask) == 2
    assert torch.equal(packed.vision.condition_mask[0], expected_control_mask)
    assert torch.equal(packed.vision.condition_mask[1], expected_target_mask)


@pytest.mark.L0
def test_multiview_action_packing_resets_temporal_positions_per_view() -> None:
    """Camera-major action tokens restart their local mRoPE time for each camera."""
    input_text_indexes = [[10]]
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
            has_action=True,
            condition_frame_indexes_action=list(range(6)),
            action_start_frame_offset=1,
        )
    ]
    input_timesteps = torch.tensor([0.25], dtype=torch.float32)  # [B]
    vision_tokens = torch.zeros((1, 1, 4, 1, 1), dtype=torch.float32)  # [1,C,T,H,W]
    action_tokens = torch.arange(24, dtype=torch.float32).reshape(6, 4)  # [T_action,D]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision_tokens],
        x0_tokens_action=[action_tokens],
        num_views_per_vision_item=[2],
        num_views_per_action_item=[2],
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_indexes,
        gen_data_clean=gen_data_clean,
        input_timesteps=input_timesteps,
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
    )

    assert packed.action is not None
    assert packed.num_views_per_action_item == [2]
    assert torch.equal(packed.action.tokens[0], action_tokens)  # [T_action,D]
    action_positions = packed.position_ids[:, packed.action.sequence_indexes]  # [3,T_action]
    expected_action_t = torch.tensor([4, 5, 6, 4, 5, 6], dtype=torch.long)  # [T_action]
    expected_spatial = torch.zeros(6, dtype=torch.long)  # [T_action]
    expected_condition_mask = torch.ones((6, 1), dtype=torch.float32)  # [T_action,1]

    assert torch.equal(action_positions[0], expected_action_t)  # [T_action]
    assert torch.equal(action_positions[1], expected_spatial)  # [T_action]
    assert torch.equal(action_positions[2], expected_spatial)  # [T_action]
    assert torch.equal(packed.action.condition_mask[0], expected_condition_mask)  # [T_action,1]
    assert packed.action.noisy_frame_indexes[0].numel() == 0


@pytest.mark.L0
def test_action_items_are_counted_against_the_samples_that_packed_them() -> None:
    """A batch where only some samples carry actions records which ones did.

    This is what a multiview stream packs when only part of it ships camera-pose
    sidecars: the action items are a short flat list, and the per-sample counts are the
    only record of which sample each one belongs to.
    """
    sequence_plans = [
        SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0]),
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
            has_action=True,
            condition_frame_indexes_action=[0, 1, 2],
            action_start_frame_offset=1,
        ),
    ]
    vision_tokens = torch.zeros((1, 1, 3, 1, 1), dtype=torch.float32)  # [1,C,T,H,W]
    action_tokens = torch.arange(12, dtype=torch.float32).reshape(3, 4)  # [T_action,D]
    gen_data_clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[vision_tokens, vision_tokens],
        x0_tokens_action=[action_tokens],
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[10], [11]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.tensor([0.25, 0.25], dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
    )

    assert packed.action is not None
    assert len(packed.action.token_shapes) == 1
    assert packed.num_action_items_per_sample == [0, 1]


@pytest.mark.L0
def test_action_item_counts_are_absent_for_a_batch_with_no_actions() -> None:
    """Without an action stream there is nothing to group, which is what ``None`` says."""
    sequence_plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros((1, 1, 2, 1, 1), dtype=torch.float32)],  # [1,C,T,H,W]
    )

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[10]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.tensor([0.25], dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
    )

    assert packed.action is None
    assert packed.num_action_items_per_sample is None


@pytest.mark.L0
def test_multiview_condition_views_require_per_camera_vae_metadata() -> None:
    sequence_plans = [SequencePlan(has_text=True, has_vision=True, condition_view_indexes_vision=[0])]
    vision_tokens = torch.zeros(1, 1, 2, 1, 1, dtype=torch.float32)  # [B,C,T,H,W]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision_tokens],
    )

    with pytest.raises(ValueError, match="requires per-camera VAE metadata"):
        pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=[[10]],
            gen_data_clean=gen_data_clean,
            input_timesteps=torch.tensor([0.25], dtype=torch.float32),  # [B]
            special_tokens=SPECIAL_TOKENS,
            temporal_compression_factor=1,
        )


@pytest.mark.L0
def test_joint_cam_lidar_view_completion_masks_known_cameras_and_conditioning_lidar() -> None:
    """A joint sample can complete cameras while the LiDAR target is clean conditioning.

    The two streams carry independent condition sets: the vision stream unions the whole
    known cameras into its mask, and the LiDAR stream marks its target clean without
    touching which cameras are generated.
    """
    latent_channels = 16
    camera_items = [torch.zeros(1, latent_channels, 6, 1, 1) for _ in range(2)]  # each [1,C,V*T,H,W]
    lidar_items = [torch.zeros(1, 128, 4, 1, 1) for _ in range(2)]  # each [1,C_lidar,T,H,W]
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=camera_items,
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
        fps_vision=torch.tensor([30.0], dtype=torch.float32),
        x0_tokens_lidar=lidar_items,
        num_lidar_items_per_sample=[2],
        fps_lidar=torch.tensor([10.0], dtype=torch.float32),
    )
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=True,
            condition_frame_indexes_vision=[],
            condition_view_indexes_vision=[1],
            # Every sweep named, which is what the joint formatter emits for conditioning LiDAR.
            condition_frame_indexes_lidar=[0, 1, 2, 3],
            vision_temporal_position_groups=[0, 0],
        )
    ]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.tensor([0.25], dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
        lidar_temporal_compression_factor=1,
    )

    assert packed.vision is not None
    assert packed.lidar is not None
    # Camera control stays fully clean; the camera target keeps only view 1 clean, so views 0
    # and 2 are still noised and supervised.
    assert torch.equal(packed.vision.condition_mask[0], torch.ones((6, 1, 1), dtype=torch.float32))
    assert torch.equal(
        packed.vision.condition_mask[1],
        torch.tensor([[[0.0]], [[0.0]], [[1.0]], [[1.0]], [[0.0]], [[0.0]]]),  # [V*T,1,1]
    )
    # Both LiDAR items are clean: the control by position, the target by its named sweeps.
    assert torch.equal(packed.lidar.condition_mask[0], torch.ones((4, 1, 1), dtype=torch.float32))
    assert torch.equal(packed.lidar.condition_mask[1], torch.ones((4, 1, 1), dtype=torch.float32))


@pytest.mark.L0
def test_joint_cam_lidar_generated_lidar_is_unaffected_by_camera_view_completion() -> None:
    """View completion must not leak into the LiDAR stream's own conditioning."""
    latent_channels = 16
    gen_data_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, latent_channels, 6, 1, 1) for _ in range(2)],
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
        fps_vision=torch.tensor([30.0], dtype=torch.float32),
        x0_tokens_lidar=[torch.zeros(1, 128, 4, 1, 1) for _ in range(2)],
        num_lidar_items_per_sample=[2],
        fps_lidar=torch.tensor([10.0], dtype=torch.float32),
    )
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=True,
            condition_view_indexes_vision=[1],
            condition_frame_indexes_lidar=[],
            vision_temporal_position_groups=[0, 0],
        )
    ]

    packed = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.tensor([0.25], dtype=torch.float32),  # [B]
        special_tokens=SPECIAL_TOKENS,
        temporal_compression_factor=1,
        lidar_temporal_compression_factor=1,
    )

    assert packed.lidar is not None
    # The LiDAR target stays fully noised even though two camera views are clean.
    assert torch.equal(packed.lidar.condition_mask[1], torch.zeros((4, 1, 1), dtype=torch.float32))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("lidar_patch_size, spatial_shape", [(None, (4, 57)), (1, (8, 113)), ((1, 2), (8, 57))])
def test_lidar_patch_override_preserves_camera_grid_and_control_mask(
    lidar_patch_size: int | tuple[int, int] | None, spatial_shape: tuple[int, int]
) -> None:
    """Production's odd-width LiDAR grid changes independently of the RGB grid."""
    data, plans = _joint_cam_lidar_data()
    data.x0_tokens_lidar = [torch.randn(1, 128, 4, 8, 113) for _ in range(2)]  # each [1,C,T,H,W]
    packed = pack_input_sequence(
        sequence_plans=plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=data,
        input_timesteps=torch.ones(1),  # [B]
        special_tokens=SPECIAL_TOKENS,
        latent_patch_size=2,
        lidar_patch_spatial_hw=lidar_patch_size,
        enable_fps_modulation=True,
        base_fps=30.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
    )
    h, w = spatial_shape
    assert packed.vision.token_shapes == [(3, 1, 1)] * 2
    assert packed.vision.mse_loss_indexes.numel() == 3
    assert packed.lidar.token_shapes == [(4, h, w)] * 2
    assert packed.lidar.sequence_indexes.numel() == 2 * 4 * h * w
    assert packed.lidar.mse_loss_indexes.numel() == 4 * h * w
    assert [bool(mask.all()) for mask in packed.lidar.condition_mask] == [True, False]
    positions = packed.position_ids[:, packed.lidar.sequence_indexes]  # [3,N_lidar]
    expected_time = torch.arange(4).repeat_interleave(h * w).float() * 0.75  # [N_item]
    torch.testing.assert_close(positions[0, : 4 * h * w] - positions[0, 0], expected_time)
    assert positions[1].max() == h - 1
    assert positions[2].max() == w - 1

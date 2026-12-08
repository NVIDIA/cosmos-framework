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

"""Paired super-resolution workflow: configs, sample validation, LR crop and packing.

Ported from the legacy ``unit_tests/test_high_resolution_workflow.py`` (tracked change, 673ce7641df).
"""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.configs.base.defaults.high_resolution import (
    HighResolutionConfig,
    HighResolutionModality,
    ResolutionCapability,
)
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.generator.conditioning.superresolution_helpers import (
    crop_scaled_condition_items,
    resolve_hr_sr_loss_multiplier,
    sequence_lr_conditioning_enabled,
    validate_sr_training_samples,
)
from cosmos_framework.data.sequence_packing import SequencePlan, pack_input_sequence
from cosmos_framework.datasets.generator.utils import IMAGE_RES_SIZE_INFO, VIDEO_RES_SIZE_INFO
from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface
from cosmos_framework.trainer.pipelines.mot import pipeline as mot_pipeline_module
from cosmos_framework.trainer.pipelines.mot.config import RectifiedFlowTrainingConfig
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline


class _FakeWanTokenizer(Wan2pt2VAEInterface):
    spatial_compression_factor: int = 2
    temporal_compression_factor: int = 4
    encode_chunk_frames: dict[str, int] = {"480": 8, "720": 8, "1080": 8}

    def __init__(self) -> None:
        pass


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("high_resolution", "expected"),
    (
        (None, False),
        (SimpleNamespace(enabled=False, sr_workflow="sequence_lr_conditioning"), False),
        (SimpleNamespace(enabled=True, sr_workflow="none"), False),
        (SimpleNamespace(enabled=True, sr_workflow="unknown_workflow"), False),
        (SimpleNamespace(enabled=True, sr_workflow="sequence_lr_conditioning"), True),
    ),
)
def test_sequence_lr_conditioning_requires_enabled_matching_workflow(
    high_resolution: SimpleNamespace | None,
    expected: bool,
) -> None:
    config = SimpleNamespace() if high_resolution is None else SimpleNamespace(high_resolution=high_resolution)

    assert sequence_lr_conditioning_enabled(config) is expected


def _scaled_lr_plan(scale: tuple[float, float]) -> SequencePlan:
    return SequencePlan(
        has_text=True,
        has_vision=True,
        share_vision_temporal_positions=True,
        vision_spatial_position_scales=[scale, None],
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("lr_latent_hw", "hr_bucket_latent_hw", "hr_target_latent_hw", "expected_crop_hw"),
    (
        # 960x544 LR of a 1920x1080 frame: the 67-row HR content needs all 34 LR rows.
        ((34, 60), (68, 120), (67, 120), (34, 60)),
        # 480x272 LR (4x).
        ((17, 30), (68, 120), (67, 120), (17, 30)),
        # 1280x720 LR of the 1920x1088 bucket: non-integer and per-axis ratios.
        ((45, 80), (68, 120), (67, 120), (45, 80)),
        # A 1920x800 frame pads to the 1088 bucket; LR rows that cover only padding are dropped.
        ((34, 60), (68, 120), (50, 120), (25, 60)),
        # An unpadded 1664x1248 frame with its 832x624 LR.
        ((39, 52), (78, 104), (78, 104), (39, 52)),
    ),
)
def test_scaled_lr_item_keeps_the_lr_rows_covering_hr_content(
    lr_latent_hw: tuple[int, int],
    hr_bucket_latent_hw: tuple[int, int],
    hr_target_latent_hw: tuple[int, int],
    expected_crop_hw: tuple[int, int],
) -> None:
    lr_latent = torch.randn(1, 2, 3, *lr_latent_hw)  # [B,C,T,h,w]
    hr_latent = torch.randn(1, 2, 3, *hr_target_latent_hw)  # [B,C,T,H,W], padding already removed
    # The data path scales LR positions by HR bucket over LR size.
    scale = (hr_bucket_latent_hw[0] / lr_latent_hw[0], hr_bucket_latent_hw[1] / lr_latent_hw[1])

    cropped = crop_scaled_condition_items([lr_latent, hr_latent], [2], [_scaled_lr_plan(scale)])

    assert cropped is not None
    assert torch.equal(cropped[0], lr_latent[..., : expected_crop_hw[0], : expected_crop_hw[1]])
    assert cropped[1] is hr_latent


@pytest.mark.L0
@pytest.mark.CPU
def test_scaled_lr_crop_follows_each_samples_own_items() -> None:
    legacy = torch.randn(1, 2, 1, 8, 8)  # [B,C,T,H,W]
    lr_latent = torch.randn(1, 2, 1, 34, 60)  # [B,C,T,h,w]
    hr_latent = torch.randn(1, 2, 1, 50, 120)  # [B,C,T,H,W]
    plans = [SequencePlan(has_text=True, has_vision=True), _scaled_lr_plan((2.0, 2.0))]

    cropped = crop_scaled_condition_items([legacy, lr_latent, hr_latent], [1, 2], plans)

    assert cropped is not None
    assert cropped[0] is legacy
    assert tuple(cropped[1].shape[-2:]) == (25, 60)
    assert cropped[2] is hr_latent


@pytest.mark.L0
@pytest.mark.CPU
def test_unscaled_batches_and_misaligned_scales_are_handled_before_packing() -> None:
    items = [torch.randn(1, 2, 1, 4, 4)]  # list[[B,C,T,H,W]]
    assert crop_scaled_condition_items(items, None, [SequencePlan(has_text=True, has_vision=True)]) is items

    with pytest.raises(ValueError, match="one entry per vision item"):
        crop_scaled_condition_items(
            [torch.randn(1, 2, 1, 2, 2), torch.randn(1, 2, 1, 4, 4)],
            [2],
            [SequencePlan(has_text=True, has_vision=True, vision_spatial_position_scales=[(2.0, 2.0)])],
        )


def _resolution_capability(
    modality: HighResolutionModality,
    num_frames: int,
    *,
    lr_resolution: str = "480",
) -> ResolutionCapability:
    return ResolutionCapability(
        modality=modality,
        hr_resolution="1080",
        num_frames=num_frames,
        tokenizer_resolution="1080",
        lr_resolution=lr_resolution,
    )


def _high_resolution_config(
    modality: HighResolutionModality,
    num_frames: int,
) -> HighResolutionConfig:
    return HighResolutionConfig(
        enabled=True,
        sr_workflow="sequence_lr_conditioning",
        capabilities=[_resolution_capability(modality, num_frames)],
    )


def _model_config(high_resolution: HighResolutionConfig | None = None) -> SimpleNamespace:
    if high_resolution is not None:
        high_resolution.inference_capabilities_enabled = True
    config = SimpleNamespace(
        action_gen=False,
        sound_gen=False,
        resolution="480",
        tokenizer=SimpleNamespace(
            temporal_compression_factor=4,
            pad_frames=0,
            encode_chunk_frames={"272": 8, "480": 8, "544": 8, "1080": 8},
        ),
        rectified_flow_inference_config=SimpleNamespace(shift=10.0),
        video_temporal_causal=False,
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
    )
    if high_resolution is not None:
        config.high_resolution = high_resolution
    return config


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("enabled", "workflow", "capabilities", "message"),
    [
        (True, "none", [_resolution_capability("text2image", 1)], "requires an SR workflow"),
        (False, "sequence_lr_conditioning", [_resolution_capability("text2image", 1)], "requires an SR workflow"),
        (False, "none", [_resolution_capability("text2image", 1)], "apply only to an LR-to-HR workflow"),
        (True, "sequence_lr_conditioning", [], "at least one capability"),
        (True, "per_step_lr_conditioning", [_resolution_capability("text2image", 1)], "sr_workflow"),
        (True, "aligned_lr_initialization", [_resolution_capability("text2image", 1)], "sr_workflow"),
    ],
)
def test_lr_workflow_config_rejects_incomplete_capabilities_and_removed_workflows(
    enabled: bool,
    workflow: str,
    capabilities: list[ResolutionCapability],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        HighResolutionConfig(enabled=enabled, sr_workflow=workflow, capabilities=capabilities)


@pytest.mark.L0
@pytest.mark.CPU
def test_resolution_capability_requires_an_lr_input_resolution() -> None:
    with pytest.raises(TypeError, match="lr_resolution"):
        _resolution_capability("text2image", 1, lr_resolution=None)  # type: ignore[arg-type]


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_sample_type_selects_configured_loss_scale() -> None:
    assert (
        resolve_hr_sr_loss_multiplier(
            {"sr_sample_type": ["paired_sr", "paired_sr"]},
            batch_size=2,
            configured_scale=2.5,
        )
        == 2.5
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_legacy_batch_preserves_unit_loss_scale() -> None:
    assert resolve_hr_sr_loss_multiplier({}, batch_size=2, configured_scale=2.5) == 1.0


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("invalid_scale", (-1.0, float("inf"), float("-inf"), float("nan")))
def test_hr_sr_loss_scale_rejects_negative_or_nonfinite_values(invalid_scale: float) -> None:
    with pytest.raises(ValueError):
        RectifiedFlowTrainingConfig(hr_sr_loss_scale=invalid_scale)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("sample_types", "message"),
    [
        (["paired_sr", None], "must not mix"),
        (["direct_hr", "direct_hr"], "Unsupported sr_sample_type"),
    ],
)
def test_hr_sr_loss_scale_rejects_ambiguous_sample_abi(sample_types: list[str | None], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_hr_sr_loss_multiplier(
            {"sr_sample_type": sample_types},
            batch_size=2,
            configured_scale=2.5,
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("lr_resolution", "scale"), (("544", 2), ("272", 4)))
def test_sr_input_resolution_families_are_vae_aligned_scaled_1080_inputs(lr_resolution: str, scale: int) -> None:
    assert IMAGE_RES_SIZE_INFO[lr_resolution] == VIDEO_RES_SIZE_INFO[lr_resolution]
    assert IMAGE_RES_SIZE_INFO[lr_resolution].keys() == IMAGE_RES_SIZE_INFO["1080"].keys()
    for aspect_ratio, (hr_width, hr_height) in IMAGE_RES_SIZE_INFO["1080"].items():
        lr_width, lr_height = IMAGE_RES_SIZE_INFO[lr_resolution][aspect_ratio]
        # Each LR side is the scaled HR side rounded down to the 16-pixel VAE grid.
        assert (lr_width, lr_height) == (hr_width // scale // 16 * 16, hr_height // scale // 16 * 16)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("resolution_sizes", (IMAGE_RES_SIZE_INFO, VIDEO_RES_SIZE_INFO))
@pytest.mark.parametrize("aspect_ratio", ("1,1", "4,3", "3,4", "16,9", "9,16"))
@pytest.mark.parametrize("num_frames", (1, 17))
@pytest.mark.parametrize("lr_resolution", ("272", "544", "720"))
def test_paired_sr_training_sample_accepts_every_declared_lr_to_1080_size(
    resolution_sizes: dict[str, dict[str, tuple[int, int]]],
    aspect_ratio: str,
    num_frames: int,
    lr_resolution: str,
) -> None:
    lr_width, lr_height = resolution_sizes[lr_resolution][aspect_ratio]
    capability = _resolution_capability(
        "text2image" if num_frames == 1 else "text2video", num_frames, lr_resolution=lr_resolution
    )
    data_batch = {
        "sr_sample_type": ["paired_sr"],
        "sr_modality": [capability.modality],
        "sr_lr_tokenizer_resolution": [lr_resolution],
    }

    validate_sr_training_samples(
        data_batch,
        [torch.zeros(3, num_frames, lr_height, lr_width, dtype=torch.uint8)],  # list[[C,T,H,W]]
        [capability],
        [resolution_sizes["1080"][aspect_ratio]],
        resolution_sizes,
        sr_workflow="sequence_lr_conditioning",
    )


_LR_1X1_720 = torch.zeros(3, 1, 960, 960, dtype=torch.uint8)  # [C,T,H,W]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("data_batch", "lr_item", "message"),
    [
        ({"sr_sample_type": ["paired_sr"]}, _LR_1X1_720, "requires sr_modality"),
        ({"sr_sample_type": ["direct_hr"]}, _LR_1X1_720, "Unsupported sr_sample_type"),
        ({"sr_lr_tokenizer_resolution": ["720"]}, _LR_1X1_720, "requires sr_sample_type='paired_sr'"),
        ({"sr_sample_type": ["paired_sr"], "sr_modality": ["text2image"]}, _LR_1X1_720, "missing metadata"),
        (
            {"sr_sample_type": ["paired_sr"], "sr_modality": ["text2image"], "sr_lr_tokenizer_resolution": ["480"]},
            _LR_1X1_720,
            "expected '720'",
        ),
        (
            {"sr_sample_type": ["paired_sr"], "sr_modality": ["text2image"], "sr_lr_tokenizer_resolution": ["720"]},
            torch.zeros(3, 1, 720, 1280, dtype=torch.uint8),  # [C,T,H,W]
            "expected 960x960",
        ),
        (
            {"sr_sample_type": ["paired_sr"], "sr_modality": ["text2image"], "sr_lr_tokenizer_resolution": ["720"]},
            torch.zeros(3, 1, 960, 960),  # [C,T,H,W]
            "requires uint8 LR pixels",
        ),
        (
            {"sr_sample_type": ["paired_sr"], "sr_modality": ["text2image"], "sr_lr_tokenizer_resolution": ["720"]},
            torch.zeros(2, 3, 1, 960, 960, dtype=torch.uint8),  # [B,C,T,H,W]
            "requires one LR item",
        ),
        (
            {"sr_sample_type": ["paired_sr"], "sr_modality": ["text2image"], "sr_lr_tokenizer_resolution": ["720"]},
            torch.zeros(960, 960, dtype=torch.uint8),  # [H,W]
            "requires an LR item shaped",
        ),
    ],
)
def test_paired_sr_training_sample_rejects_incomplete_or_mismatched_fields(
    data_batch: dict[str, list[object]],
    lr_item: torch.Tensor,
    message: str,
) -> None:
    capability = _resolution_capability("text2image", 1, lr_resolution="720")

    with pytest.raises(ValueError, match=message):
        validate_sr_training_samples(
            data_batch,
            [lr_item],
            [capability],
            [IMAGE_RES_SIZE_INFO["1080"]["1,1"]],
            IMAGE_RES_SIZE_INFO,
            sr_workflow="sequence_lr_conditioning",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_sample_accepts_a_three_dimensional_image_lr() -> None:
    lr_width, lr_height = IMAGE_RES_SIZE_INFO["720"]["1,1"]
    validate_sr_training_samples(
        {"sr_sample_type": ["paired_sr"], "sr_modality": ["text2image"], "sr_lr_tokenizer_resolution": ["720"]},
        [torch.zeros(3, lr_height, lr_width, dtype=torch.uint8)],  # list[[C,H,W]]
        [_resolution_capability("text2image", 1, lr_resolution="720")],
        [IMAGE_RES_SIZE_INFO["1080"]["1,1"]],
        IMAGE_RES_SIZE_INFO,
        sr_workflow="sequence_lr_conditioning",
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_metadata_is_optional_for_legacy_batches() -> None:
    capability = _resolution_capability("text2image", 1, lr_resolution="720")
    validate_sr_training_samples(
        {},
        [_LR_1X1_720],
        [capability],
        [IMAGE_RES_SIZE_INFO["1080"]["1,1"]],
        IMAGE_RES_SIZE_INFO,
        sr_workflow="sequence_lr_conditioning",
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_sr_modality_is_rejected_for_non_paired_samples() -> None:
    capability = _resolution_capability("text2image", 1, lr_resolution="720")
    data_batch: dict[str, list[str]] = {"sr_modality": ["text2image"]}

    with pytest.raises(ValueError, match="sr_modality.*requires sr_sample_type='paired_sr'"):
        validate_sr_training_samples(
            data_batch,
            [_LR_1X1_720],
            [capability],
            [IMAGE_RES_SIZE_INFO["1080"]["1,1"]],
            IMAGE_RES_SIZE_INFO,
            sr_workflow="sequence_lr_conditioning",
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("sr_workflow", ("none", "per_step_lr_conditioning"))
def test_paired_sr_training_sample_rejects_workflows_without_sequence_lr_conditioning(sr_workflow: str) -> None:
    lr_width, lr_height = IMAGE_RES_SIZE_INFO["720"]["1,1"]
    capability = _resolution_capability("text2image", 1, lr_resolution="720")
    data_batch = {
        "sr_sample_type": ["paired_sr"],
        "sr_modality": ["text2image"],
        "sr_lr_tokenizer_resolution": ["720"],
    }

    with pytest.raises(ValueError, match="require the sequence LR-conditioning workflow"):
        validate_sr_training_samples(
            data_batch,
            [torch.zeros(3, 1, lr_height, lr_width, dtype=torch.uint8)],  # list[[C,T,H,W]]
            [capability],
            [IMAGE_RES_SIZE_INFO["1080"]["1,1"]],
            IMAGE_RES_SIZE_INFO,
            sr_workflow=sr_workflow,
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_sample_checks_lr_frames_against_a_longer_sample_frame_count() -> None:
    lr_width, lr_height = VIDEO_RES_SIZE_INFO["480"]["16,9"]
    capability = _resolution_capability("video2video", 97)
    data_batch = {
        "sr_sample_type": ["paired_sr"],
        "sr_modality": ["video2video"],
        "sr_lr_tokenizer_resolution": ["480"],
    }

    def lr_items(lr_frames: int) -> list[torch.Tensor]:
        return [torch.zeros(3, lr_frames, lr_height, lr_width, dtype=torch.uint8)]  # list[[C,T,H,W]]

    arguments = ([capability], [VIDEO_RES_SIZE_INFO["1080"]["16,9"]], VIDEO_RES_SIZE_INFO)
    validate_sr_training_samples(
        data_batch, lr_items(97), *arguments, sr_workflow="sequence_lr_conditioning", num_frames=[97]
    )
    with pytest.raises(ValueError, match="has 101 LR frames; expected 97"):
        validate_sr_training_samples(
            data_batch, lr_items(101), *arguments, sr_workflow="sequence_lr_conditioning", num_frames=[97]
        )


def _inference_model_with_clean_state(high_resolution: HighResolutionConfig | None) -> SimpleNamespace:
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=True,
        x0_tokens_vision=[torch.zeros(1, 1, 1, 1)],  # [B,C,T,H_latent,W_latent]
    )
    return SimpleNamespace(
        input_video_key="video",
        input_image_key="images",
        config=_model_config(high_resolution),
        get_data_and_condition=lambda *_args, **_kwargs: clean,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_inference_rejects_an_lr_source_without_sequence_lr_conditioning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mot_pipeline_module,
        "build_sequence_plans_from_data_batch",
        lambda **_kwargs: [_scaled_lr_plan((2.0, 2.0))],
    )

    with pytest.raises(ValueError, match="requires a checkpoint with sequence LR conditioning"):
        MoTPipeline.prepare_sampling_batch(
            _inference_model_with_clean_state(None),
            {"ai_caption": ["prompt"]},
            has_negative_prompt=False,
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_scaled_lr_items_pack_onto_hr_patch_coordinates() -> None:
    lr_latent = torch.zeros(1, 4, 1, 2, 4)  # [B,C,T,h,w]: a 32x64 LR of a 64x128 bucket
    hr_latent = torch.zeros(1, 4, 1, 4, 8)  # [B,C,T,H,W]
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=True,
        x0_tokens_vision=[lr_latent, hr_latent],
        num_vision_items_per_sample=[2],
    )

    packed = pack_input_sequence(
        sequence_plans=[_scaled_lr_plan((2.0, 2.0))],
        input_text_indexes=[[3]],
        gen_data_clean=clean,
        input_timesteps=torch.full((1,), 0.5),  # [B]
        special_tokens={"eos_token_id": 0, "start_of_generation": 1, "end_of_generation": 2},
        latent_patch_size=2,
    )

    position_ids = packed.position_ids  # [3,N]
    assert isinstance(position_ids, torch.Tensor)
    start = 1 + 2  # caption + EOS + BOV
    lr_ids = position_ids[:, start : start + 2].reshape(3, 1, 1, 2)  # [3,T,h_patch,w_patch]
    hr_ids = position_ids[:, start + 2 : start + 10].reshape(3, 1, 2, 4)  # [3,T,H_patch,W_patch]
    assert torch.equal(lr_ids[0], hr_ids[0, :, :1, :2])
    assert torch.equal(lr_ids[1, 0, 0], torch.tensor([0.5, 0.5]))
    assert torch.equal(lr_ids[2, 0, 0], torch.tensor([0.5, 2.5]))
    assert packed.vision is not None
    assert set(packed.vision.mse_loss_indexes.tolist()) == set(range(start + 2, start + 10))

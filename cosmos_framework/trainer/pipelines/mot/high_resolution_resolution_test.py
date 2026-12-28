# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Paired super-resolution resolution routing and VAE-encode behavior.

Ported from the legacy ``models/high_resolution_resolution_test.py`` (tracked change, 673ce7641df).
"""

from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.configs.base.defaults.high_resolution import (
    HighResolutionConfig,
    HighResolutionModality,
    ResolutionCapability,
)
from cosmos_framework.data.generator.conditioning.superresolution_helpers import (
    crop_scaled_condition_items,
)
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.utils import (
    EXACT_SUPER_RESOLUTION_INPUT_SIZE_INFO,
    HIGH_RESOLUTION_FAMILY_SIZE_INFO,
    IMAGE_RES_SIZE_INFO,
    SR_IMAGE_TO_VIDEO_MODALITY,
    SR_LR_TOKENIZER_RESOLUTION_KEY,
    SR_MODALITY_KEY,
    SR_PAIRED_SAMPLE_TYPE,
    SR_SAMPLE_TYPE_KEY,
    VIDEO_RES_SIZE_INFO,
)
from cosmos_framework.inference.preprocessing.high_resolution_runtime import (
    compute_high_resolution_vision_tokens,
)
from cosmos_framework.runtime.manifests import wan2pt2 as wan2pt2_module
from cosmos_framework.trainer.pipelines.mot import executor as executor_module
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline


class _FakeWanTokenizer:
    is_causal: bool = True
    latent_ch: int = 48
    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4
    encode_chunk_frames: dict[str, int] = {"544": 8, "720": 8, "1080": 8}

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // self.temporal_compression_factor

    def get_pixel_num_frames(self, num_latent_frames: int) -> int:
        return (num_latent_frames - 1) * self.temporal_compression_factor + 1


@pytest.mark.L0
@pytest.mark.CPU
def test_super_resolution_families_are_vae_aligned_and_shared_by_image_and_video() -> None:
    for resolution, aspect_ratios in {
        **HIGH_RESOLUTION_FAMILY_SIZE_INFO,
        **EXACT_SUPER_RESOLUTION_INPUT_SIZE_INFO,
    }.items():
        assert IMAGE_RES_SIZE_INFO[resolution] == aspect_ratios
        assert VIDEO_RES_SIZE_INFO[resolution] == aspect_ratios
        for width, height in aspect_ratios.values():
            assert width % 16 == 0 and height % 16 == 0
    # 1920x1088 -> 120x68 latent -> 60x34 patches, times 5 latent frames for 17 pixel frames.
    assert (
        compute_high_resolution_vision_tokens(
            (1920, 1088),
            num_frames=17,
            spatial_compression_factor=16,
            temporal_compression_factor=4,
            patch_spatial=2,
        )
        == 60 * 34 * 5
    )


def _inference_encode_model() -> SimpleNamespace:
    model = SimpleNamespace(
        tokenizer_vision_gen=_FakeWanTokenizer(),
        _encode_vision_item=Mock(),
    )
    model._encode_vision_x0_tokens_prefix = MethodType(MoTPipeline._encode_vision_x0_tokens_prefix, model)
    model._vision_prefix_encode_applicable = MethodType(MoTPipeline._vision_prefix_encode_applicable, model)
    return model


@pytest.mark.L0
@pytest.mark.CPU
def test_sr_hr_target_skips_zero_target_vae_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _inference_encode_model()
    pixels = torch.zeros(1, 3, 5, 32, 48)  # [B,C,T,H,W]

    with torch.no_grad():
        latents = MoTPipeline._encode_vision_x0_tokens(
            model,
            [pixels],
            num_vision_items_per_sample=None,
            vision_condition_indexes=[[]],
            vision_tokenizer_resolutions=["1080"],
        )

    assert len(latents) == 1
    assert latents[0].shape == (1, 48, 2, 2, 3)
    assert latents[0].dtype == torch.float32
    assert torch.count_nonzero(latents[0]).item() == 0
    model._encode_vision_item.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_condition_legacy_inference_keeps_full_vae_encode() -> None:
    model = _inference_encode_model()
    pixels = torch.zeros(1, 3, 5, 32, 48)  # [B,C,T,H,W]
    encoded = torch.ones(1, 48, 2, 2, 3)  # [B,C_latent,T_latent,H_latent,W_latent]
    model._encode_vision_item.return_value = encoded

    with torch.no_grad():
        latents = MoTPipeline._encode_vision_x0_tokens(
            model,
            [pixels],
            num_vision_items_per_sample=None,
            vision_condition_indexes=[[]],
        )

    assert len(latents) == 1
    assert latents[0] is encoded
    model._encode_vision_item.assert_called_once_with(pixels, num_views=1)


@pytest.mark.L0
@pytest.mark.CPU
def test_explicit_hr_conditioned_inference_still_encodes_clean_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _inference_encode_model()
    pixels = torch.zeros(1, 3, 5, 32, 48)  # [B,C,T,H,W]

    def encode_prefix(
        state: torch.Tensor,  # [B,C,T,H,W]
        *,
        num_views: int,
    ) -> torch.Tensor:  # [B,C_latent,T_latent,H_latent,W_latent]
        assert num_views == 1
        assert state.shape == (1, 3, 1, 32, 48)
        return torch.ones(1, 48, 1, 2, 3)  # [B,C_latent,T_latent,H_latent,W_latent]

    model._encode_vision_item.side_effect = encode_prefix
    with torch.no_grad():
        latents = MoTPipeline._encode_vision_x0_tokens(
            model,
            [pixels],
            num_vision_items_per_sample=None,
            vision_condition_indexes=[[0]],
            vision_tokenizer_resolutions=["1080"],
        )

    assert len(latents) == 1
    assert latents[0].shape == (1, 48, 2, 2, 3)
    torch.testing.assert_close(latents[0][:, :, :1], torch.ones(1, 48, 1, 2, 3))
    torch.testing.assert_close(latents[0][:, :, 1:], torch.zeros(1, 48, 1, 2, 3))
    model._encode_vision_item.assert_called_once()


@pytest.mark.L0
@pytest.mark.CPU
def test_multi_item_inference_without_routes_keeps_full_vae_encode() -> None:
    model = _inference_encode_model()
    control = torch.ones(1, 3, 1, 32, 48)  # [B,C,1,H,W]
    target = torch.zeros(1, 3, 17, 32, 48)  # [B,C,T,H,W]
    encoded_control = torch.ones(1, 48, 1, 2, 3)  # [B,C_latent,1,H_latent,W_latent]
    encoded_target = torch.zeros(1, 48, 5, 2, 3)  # [B,C_latent,T_latent,H_latent,W_latent]
    model._encode_vision_item.side_effect = [encoded_control, encoded_target]

    with torch.no_grad():
        latents = MoTPipeline._encode_vision_x0_tokens(
            model,
            [control, target],
            num_vision_items_per_sample=[2],
            vision_condition_indexes=[[]],
        )

    assert latents[0] is encoded_control
    assert latents[1] is encoded_target
    assert model._encode_vision_item.call_count == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_inference_encodes_the_lr_and_skips_the_zero_hr_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _inference_encode_model()
    lr = torch.ones(1, 3, 17, 16, 32)  # [B,C,T,H_lr,W_lr]
    hr = torch.zeros(1, 3, 17, 32, 64)  # [B,C,T,H,W]
    encoded_lr = torch.ones(1, 48, 5, 1, 2)  # [B,C_latent,T_latent,H_latent,W_latent]
    model._encode_vision_item.return_value = encoded_lr

    with torch.no_grad():
        latents = MoTPipeline._encode_vision_x0_tokens(
            model,
            [lr, hr],
            num_vision_items_per_sample=[2],
            vision_condition_indexes=[[]],
            vision_tokenizer_resolutions=["544", "1080"],
        )

    assert latents[0] is encoded_lr
    assert latents[1].shape == (1, 48, 5, 2, 4)
    assert torch.count_nonzero(latents[1]).item() == 0
    model._encode_vision_item.assert_called_once_with(lr, num_views=1)


@pytest.mark.L0
@pytest.mark.CPU
def test_sr_hr_target_preserves_route_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _inference_encode_model()
    pixels = torch.zeros(1, 3, 1, 32, 48)  # [B,C,T,H,W]

    with torch.no_grad(), pytest.raises(ValueError, match="absent from encode_chunk_frames"):
        MoTPipeline._encode_vision_x0_tokens(
            model,
            [pixels],
            num_vision_items_per_sample=None,
            vision_condition_indexes=[[]],
            vision_tokenizer_resolutions=["4k"],
        )

    model._encode_vision_item.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_sr_hr_target_preserves_tokenizer_validation() -> None:
    model = _inference_encode_model()
    pixels = torch.zeros(1, 3, 1, 32, 48)  # [B,C,T,H,W]

    with torch.no_grad(), pytest.raises(ValueError, match="requires the Wan2.2 vision tokenizer"):
        MoTPipeline._encode_vision_x0_tokens(
            model,
            [pixels],
            num_vision_items_per_sample=None,
            vision_condition_indexes=[[]],
            vision_tokenizer_resolutions=["1080"],
        )

    model._encode_vision_item.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_sr_hr_target_preserves_cached_encoder_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _inference_encode_model()
    model.tokenizer_vision_gen._keep_encoder_cache = True
    pixels = torch.zeros(1, 3, 5, 32, 48)  # [B,C,T,H,W]
    encoded = torch.ones(1, 48, 2, 2, 3)  # [B,C_latent,T_latent,H_latent,W_latent]
    model._encode_vision_item.return_value = encoded

    with torch.no_grad():
        latents = MoTPipeline._encode_vision_x0_tokens(
            model,
            [pixels],
            num_vision_items_per_sample=None,
            vision_condition_indexes=[[]],
            vision_tokenizer_resolutions=["1080"],
        )

    assert latents[0] is encoded
    model._encode_vision_item.assert_called_once_with(pixels, num_views=1)


@pytest.mark.L0
@pytest.mark.CPU
def test_nonempty_invalid_condition_indexes_keep_full_vae_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _inference_encode_model()
    pixels = torch.zeros(1, 3, 5, 32, 48)  # [B,C,T,H,W]
    encoded = torch.ones(1, 48, 2, 2, 3)  # [B,C_latent,T_latent,H_latent,W_latent]
    model._encode_vision_item.return_value = encoded

    with torch.no_grad():
        latents = MoTPipeline._encode_vision_x0_tokens(
            model,
            [pixels],
            num_vision_items_per_sample=None,
            vision_condition_indexes=[[99]],
            vision_tokenizer_resolutions=["1080"],
        )

    assert len(latents) == 1
    assert latents[0] is encoded
    model._encode_vision_item.assert_called_once_with(pixels, num_views=1)


def _capability(
    modality: HighResolutionModality,
    num_frames: int,
    *,
    lr_resolution: str = "720",
    hr_resolution: str = "1080",
) -> ResolutionCapability:
    return ResolutionCapability(
        modality=modality,
        hr_resolution=hr_resolution,
        num_frames=num_frames,
        tokenizer_resolution=hr_resolution,
        lr_resolution=lr_resolution,
    )


def _training_model(
    capabilities: list[ResolutionCapability],
    *,
    enabled: bool = True,
    vae_load_balance_group_size: int = 1,
) -> SimpleNamespace:
    model = SimpleNamespace(
        config=SimpleNamespace(
            high_resolution=HighResolutionConfig(
                enabled=enabled,
                sr_workflow="sequence_lr_conditioning" if enabled else "none",
                capabilities=capabilities,
            ),
            diffusion_expert_config=SimpleNamespace(patch_spatial=2),
            rectified_flow_training_config=SimpleNamespace(shift=5, shift_image=None),
            max_num_tokens_after_packing=100_000,
            parallelism=SimpleNamespace(vae_load_balance_group_size=vae_load_balance_group_size),
            video_temporal_causal=False,
        ),
        tokenizer_vision_gen=_FakeWanTokenizer(),
        input_image_key="images",
        input_video_key="video",
        llm_special_tokens={"eos_token_id": 0, "start_of_generation": 1},
        _derive_include_end_of_generation_token=lambda: False,
        _unwrap_vision_item=MoTPipeline._unwrap_vision_item,
        is_image_batch=lambda data_batch: "images" in data_batch,
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
    )
    # The executor reads its pipeline's components and config; one double serves both roles.
    model.pipeline = model
    return model


def _paired_batch(
    media_key: str,
    modality: str,
    *,
    num_frames: int = 1,
    hr_hw: tuple[int, int] = (1088, 1920),
    lr_hw: tuple[int, int] = (720, 1280),
    lr_route: str = "720",
) -> dict[str, Any]:
    """Build one paired-SR training sample with vision items [LR, HR]: a uint8 LR and a meta HR target."""
    hr_height, hr_width = hr_hw
    lr_height, lr_width = lr_hw
    frames = () if media_key == "images" else (num_frames,)
    items = [
        torch.empty(3, *frames, lr_height, lr_width, dtype=torch.uint8, device="meta"),  # [C,(T),H_lr,W_lr]
        torch.empty(3, *frames, hr_height, hr_width, device="meta"),  # [C,(T),H,W]
    ]
    return {
        media_key: [items],
        "image_size": [
            torch.tensor([lr_height, lr_width, lr_height, lr_width]),  # [4]
            torch.tensor([hr_height, hr_width, hr_height, hr_width]),  # [4]
        ],
        SR_SAMPLE_TYPE_KEY: [SR_PAIRED_SAMPLE_TYPE],
        SR_MODALITY_KEY: [modality],
        SR_LR_TOKENIZER_RESOLUTION_KEY: [lr_route],
    }


def _paired_plan(
    data_batch: dict[str, Any], media_key: str, condition_frame_indexes: list[int] | None = None
) -> SequencePlan:
    """The plan the data path writes: one temporal grid, LR positions scaled by HR bucket over LR size."""
    lr, hr = data_batch[media_key][0]
    return SequencePlan(
        has_text=True,
        has_vision=True,
        condition_frame_indexes_vision=condition_frame_indexes or [],
        share_vision_temporal_positions=True,
        vision_spatial_position_scales=[(hr.shape[-2] / lr.shape[-2], hr.shape[-1] / lr.shape[-1]), None],
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_i2v_uses_text_and_an_lr_before_a_single_hr_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability(SR_IMAGE_TO_VIDEO_MODALITY, 17, lr_resolution="544")])
    data_batch = _paired_batch("video", SR_IMAGE_TO_VIDEO_MODALITY, num_frames=17, lr_hw=(544, 960), lr_route="544")

    assert (
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model, data_batch, [_paired_plan(data_batch, "video")]
        )
        is None
    )

    lr, hr = data_batch["video"][0]
    assert tuple(lr.shape[-3:]) == (17, 544, 960)
    assert tuple(hr.shape[-3:]) == (17, 1088, 1920)
    assert data_batch["vision_tokenizer_resolution"] == ["544", "1080"]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("num_items", [1, 3])
def test_paired_sr_requires_exactly_an_lr_and_an_hr_item(monkeypatch: pytest.MonkeyPatch, num_items: int) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability(SR_IMAGE_TO_VIDEO_MODALITY, 17, lr_resolution="544")])
    data_batch = _paired_batch("video", SR_IMAGE_TO_VIDEO_MODALITY, num_frames=17, lr_hw=(544, 960), lr_route="544")
    data_batch["video"] = [[torch.empty(3, 17, 1088, 1920, device="meta")] * num_items]

    with pytest.raises(ValueError, match=r"exactly two vision items per sample, \[LR, HR\]"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model, data_batch, [SequencePlan(has_text=True, has_vision=True)]
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("share_temporal", "scales"),
    [(False, [(1088 / 720, 1920 / 1280), None]), (True, None), (True, [(2.0, 2.0), None])],
)
def test_paired_sr_training_requires_the_lr_scale_of_the_hr_bucket(
    monkeypatch: pytest.MonkeyPatch,
    share_temporal: bool,
    scales: list[tuple[float, float] | None] | None,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("image2image", 1)])
    data_batch = _paired_batch("images", "image2image")
    plan = SequencePlan(
        has_text=True,
        has_vision=True,
        share_vision_temporal_positions=share_temporal,
        vision_spatial_position_scales=scales,
    )

    with pytest.raises(ValueError, match="must share one temporal grid and scale its LR positions"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(model, data_batch, [plan])


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_flattens_per_sample_image_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("image2image", 1)])
    data_batch = _paired_batch("images", "image2image")
    lr_size, hr_size = data_batch["image_size"]
    data_batch["image_size"] = [[lr_size, hr_size]]

    MoTPipelineExecutor._prepare_high_resolution_training_batch(model, data_batch, [_paired_plan(data_batch, "images")])

    assert data_batch["image_size"] == [lr_size, hr_size]


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_rejects_radar_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("image2image", 1)])

    with pytest.raises(ValueError, match="requires text and one image or video target"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            _paired_batch("images", "image2image"),
            [SequencePlan(has_text=True, has_vision=True, has_radar=True)],
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("media_key", "modality", "num_frames"),
    [
        ("images", "text2image", 1),
        ("images", "image2image", 1),
        ("video", "text2video", 17),
        ("video", "image2video", 17),
        ("video", "video2video", 17),
    ],
)
def test_paired_sr_training_resolves_explicit_modality(
    monkeypatch: pytest.MonkeyPatch,
    media_key: str,
    modality: HighResolutionModality,
    num_frames: int,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model(
        [_capability(modality, num_frames, lr_resolution="720")],
    )
    data_batch = _paired_batch(media_key, modality, num_frames=num_frames)

    MoTPipelineExecutor._prepare_high_resolution_training_batch(
        model, data_batch, [_paired_plan(data_batch, media_key)]
    )

    assert data_batch["vision_tokenizer_resolution"] == ["720", "1080"]
    assert "output_canvas_plan" not in data_batch


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("media_key", "modality", "capability_modality", "condition_frame_indexes", "expected_error"),
    [
        ("images", None, "image2image", [], "requires sr_modality"),
        ("images", "audio2image", "image2image", [], "requires sr_modality to be one of"),
        ("images", "video2video", "video2video", [], "incompatible modality"),
        ("video", "image2image", "image2image", [], "incompatible modality"),
        ("images", "image2image", "image2image", [0], "no original conditioning"),
        ("video", "image2video", "image2video", [0], "no original conditioning"),
        ("video", "video2video", "video2video", [0], "no original conditioning"),
        ("images", "image2image", "text2image", [], "no unique checkpoint capability"),
    ],
)
def test_paired_sr_training_rejects_modality_mismatches(
    monkeypatch: pytest.MonkeyPatch,
    media_key: str,
    modality: str | None,
    capability_modality: HighResolutionModality,
    condition_frame_indexes: list[int],
    expected_error: str,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    num_frames = 1 if media_key == "images" else 17
    model = _training_model(
        [_capability(capability_modality, num_frames, lr_resolution="720")],
    )
    data_batch = _paired_batch(media_key, modality or "image2image", num_frames=num_frames)
    if modality is None:
        del data_batch[SR_MODALITY_KEY]

    with pytest.raises(ValueError, match=expected_error):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            data_batch,
            [_paired_plan(data_batch, media_key, condition_frame_indexes)],
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_rejects_modality_length_mismatch() -> None:
    model = _training_model(
        [_capability("image2image", 1, lr_resolution="720")],
    )
    data_batch = _paired_batch("images", "image2image")
    data_batch[SR_MODALITY_KEY] = ["image2image", "image2image"]

    with pytest.raises(ValueError, match="sr_modality has 2 entries for a batch of 1 samples"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            data_batch,
            [_paired_plan(data_batch, "images")],
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("case", "expected_error"),
    [
        ("undeclared_frames", "no unique checkpoint capability"),
        ("undeclared_size", "no unique checkpoint capability"),
        ("mixed_legacy_and_paired", "Every sample in a paired SR batch"),
    ],
)
def test_paired_sr_training_rejects_capability_mismatches(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_error: str,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    if case == "undeclared_frames":
        model = _training_model([_capability("video2video", 17)])
        data_batch = _paired_batch("video", "video2video", num_frames=33)
        plans = [_paired_plan(data_batch, "video")]
    elif case == "undeclared_size":
        model = _training_model([_capability("image2image", 1)])
        data_batch = _paired_batch("images", "image2image", hr_hw=(720, 1280))
        plans = [_paired_plan(data_batch, "images")]
    else:
        model = _training_model([_capability("image2image", 1)])
        data_batch = _paired_batch("images", "image2image")
        # A two-item sample without SR metadata, such as an editing pair.
        data_batch["images"].append(list(data_batch["images"][0]))
        data_batch["image_size"].extend(data_batch["image_size"])
        for key in (SR_SAMPLE_TYPE_KEY, SR_MODALITY_KEY, SR_LR_TOKENIZER_RESOLUTION_KEY):
            data_batch[key].append(None)
        plans = [_paired_plan(data_batch, "images")] * 2

    with pytest.raises(ValueError, match=expected_error):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(model, data_batch, plans)


@pytest.mark.L0
@pytest.mark.CPU
def test_vae_load_balancing_is_rejected_only_for_paired_sr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("image2image", 1)], vae_load_balance_group_size=2)
    plan = [SequencePlan(has_text=True, has_vision=True)]

    with pytest.raises(ValueError, match="vae_load_balance_group_size=1"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(model, _paired_batch("images", "image2image"), plan)

    legacy_pixels = torch.empty(3, 1088, 1920, device="meta")  # [C,H,W]
    legacy_size = torch.tensor([1088, 1920, 1088, 1920])  # [4]
    legacy_batch = {"images": [[legacy_pixels]], "image_size": [legacy_size]}
    MoTPipelineExecutor._prepare_high_resolution_training_batch(model, legacy_batch, plan)

    assert set(legacy_batch) == {"images", "image_size"}
    assert legacy_batch["images"][0][0] is legacy_pixels
    assert legacy_batch["image_size"][0] is legacy_size


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("image_size", "expected_error"),
    [
        (None, "requires per-item image_size metadata"),
        (["invalid"], "one four-value image_size entry per vision item"),
    ],
)
def test_paired_sr_training_rejects_missing_or_malformed_size_metadata(
    image_size: list[object] | None,
    expected_error: str,
) -> None:
    model = _training_model([_capability("image2image", 1)])
    data_batch = _paired_batch("images", "image2image")
    del data_batch["image_size"]
    if image_size is not None:
        data_batch["image_size"] = image_size

    with pytest.raises(ValueError, match=expected_error):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            data_batch,
            [SequencePlan(has_text=True, has_vision=True)],
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_rejects_packed_token_lower_bound_before_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("video2video", 17)])
    data_batch = _paired_batch("video", "video2video", num_frames=17)
    video = data_batch["video"][0]
    token_kwargs = dict(num_frames=17, spatial_compression_factor=16, temporal_compression_factor=4, patch_spatial=2)
    hr_tokens = compute_high_resolution_vision_tokens((1920, 1088), **token_kwargs)
    lr_tokens = compute_high_resolution_vision_tokens((1280, 720), **token_kwargs)
    # The clean LR item is packed too, so a budget that fits only the HR target and text is too small.
    model.config.max_num_tokens_after_packing = hr_tokens + lr_tokens + 1

    with pytest.raises(ValueError, match=f"requires at least {hr_tokens + lr_tokens + 2} packed tokens"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            data_batch,
            [_paired_plan(data_batch, "video")],
        )

    assert data_batch["video"][0] is video
    assert "vision_tokenizer_resolution" not in data_batch


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_counts_the_padding_free_and_cropped_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("video2video", 17)])
    data_batch = _paired_batch("video", "video2video", num_frames=17)
    # A padded sample: the HR content is 600 rows of the 1088-row canvas, and the LR content 400 of 720.
    data_batch["image_size"] = [torch.tensor([720, 1280, 400, 1280]), torch.tensor([1088, 1920, 600, 1920])]  # [4]
    plan = _paired_plan(data_batch, "video")
    # Training removes each item's padding in latent space and then crops the scaled LR to the HR content.
    latents = [
        torch.empty(1, 48, 5, 400 // 16, 1280 // 16, device="meta"),  # [1,C,T,H_lr,W_lr]
        torch.empty(1, 48, 5, 600 // 16, 1920 // 16, device="meta"),  # [1,C,T,H,W]
    ]
    packed_tokens = 2 + sum(
        latent.shape[2] * -(-latent.shape[3] // 2) * -(-latent.shape[4] // 2)
        for latent in crop_scaled_condition_items(latents, [2], [plan])
    )
    model.config.max_num_tokens_after_packing = packed_tokens

    MoTPipelineExecutor._prepare_high_resolution_training_batch(model, data_batch, [plan])

    model.config.max_num_tokens_after_packing = packed_tokens - 1
    with pytest.raises(ValueError, match=f"requires at least {packed_tokens} packed tokens"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(model, data_batch, [plan])


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("lr_route", "lr_hw"), [("544", (544, 960)), ("720", (720, 1280))])
def test_paired_sr_training_selects_the_capability_of_the_declared_lr_route(
    monkeypatch: pytest.MonkeyPatch,
    lr_route: str,
    lr_hw: tuple[int, int],
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    # Two LR routes into the same HR target, as the 720 LR evaluation experiments declare.
    model = _training_model(
        [_capability("video2video", 17, lr_resolution="544"), _capability("video2video", 17, lr_resolution="720")]
    )
    data_batch = _paired_batch("video", "video2video", num_frames=17, lr_hw=lr_hw, lr_route=lr_route)

    MoTPipelineExecutor._prepare_high_resolution_training_batch(model, data_batch, [_paired_plan(data_batch, "video")])

    assert data_batch["vision_tokenizer_resolution"] == [lr_route, "1080"]


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_rejects_target_outside_hr_family_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    # The "1080" family pads 16:9 to 1920x1088, so an unpadded 1920x1080 target matches no capability.
    model = _training_model([_capability("video2video", 17, hr_resolution="1080")])
    model.tokenizer_vision_gen.encode_chunk_frames = {"1080": 8, "720": 8}
    data_batch = _paired_batch("video", "video2video", num_frames=17, hr_hw=(1080, 1920))
    video = data_batch["video"][0]

    with pytest.raises(
        ValueError, match=r"no unique checkpoint capability for video2video, LR route '720', \(1920, 1080\)"
    ):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            data_batch,
            [SequencePlan(has_text=True, has_vision=True)],
        )

    assert data_batch["video"][0] is video
    assert "vision_tokenizer_resolution" not in data_batch


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_rejects_missing_shift_before_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("video2video", 17)])
    model.config.rectified_flow_training_config.shift = {"720": 5}
    data_batch = _paired_batch("video", "video2video", num_frames=17)
    video = data_batch["video"][0]

    with pytest.raises(ValueError, match="shifts are absent.*1080"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            data_batch,
            [_paired_plan(data_batch, "video")],
        )

    assert data_batch["video"][0] is video


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_sr_training_rejects_dynamic_shift_before_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability("video2video", 17)])
    model.config.rectified_flow_training_config.shift = {"1080": 5, "dynamic_shift_base_num_tokens_video": 4096}
    data_batch = _paired_batch("video", "video2video", num_frames=17)
    video = data_batch["video"][0]

    with pytest.raises(ValueError, match="does not support dynamic_shift_base_num_tokens_video"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(
            model,
            data_batch,
            [_paired_plan(data_batch, "video")],
        )

    assert data_batch["video"][0] is video


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("media_key", ["images", "video"])
def test_disabled_high_resolution_rejects_sr_input_before_vae(
    monkeypatch: pytest.MonkeyPatch,
    media_key: str,
) -> None:
    model = _training_model([], enabled=False)
    sequence_plans = [SequencePlan(has_text=True, has_vision=True)]
    monkeypatch.setattr(
        executor_module,
        "build_sequence_plans_from_data_batch",
        lambda **_: sequence_plans,
    )
    model._load_and_tokenize_text_data = lambda data_batch, iteration: [[10]]
    model._prepare_high_resolution_training_batch = lambda data_batch, plans: (
        MoTPipelineExecutor._prepare_high_resolution_training_batch(model, data_batch, plans)
    )
    model._apply_per_view_caption_plan = Mock()
    model.get_data_and_condition = Mock(side_effect=AssertionError("VAE encoding must not run"))
    modality = "image2image" if media_key == "images" else "video2video"
    data_batch = _paired_batch(media_key, modality, num_frames=1 if media_key == "images" else 17)

    with pytest.raises(ValueError, match="enabled checkpoint capability"):
        MoTPipelineExecutor._prepare_training_data(model, data_batch, iteration=0)

    model.get_data_and_condition.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("requested_size", [(1920, 1088), (1920, 1080), (1440, 1440)])
def test_legacy_batches_without_sr_fields_are_left_untouched(
    requested_size: tuple[int, int],
) -> None:
    model = _training_model([_capability("image2image", 1)])
    width, height = requested_size
    pixels = torch.empty(3, height, width, device="meta")  # [C,H,W]
    image_size = torch.tensor([height, width, height, width])  # [4]
    data_batch = {"images": [[pixels]], "image_size": [image_size]}

    MoTPipelineExecutor._prepare_high_resolution_training_batch(
        model,
        data_batch,
        [SequencePlan(has_text=True, has_vision=True)],
    )

    assert set(data_batch) == {"images", "image_size"}
    assert data_batch["images"][0][0] is pixels
    assert data_batch["image_size"][0] is image_size


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("media_key", "modality", "frames"), [("images", "image2image", 1), ("video", "video2video", 17)]
)
def test_mixed_packer_keeps_sr_routes_with_their_sample(
    monkeypatch: pytest.MonkeyPatch, media_key: str, modality: str, frames: int
) -> None:
    from cosmos_framework.data.generator.conditioning.batch_normalization import (
        normalize_vision_batch_inplace,
    )
    from cosmos_framework.datasets.generator.joint_dataloader import collate_mixed_samples

    monkeypatch.setattr(wan2pt2_module, "Wan2pt2VAEInterface", _FakeWanTokenizer)
    model = _training_model([_capability(modality, frames)])
    paired = _paired_batch(media_key, modality, num_frames=frames)
    sr = {key: value[0] for key, value in paired.items() if key != "image_size"}
    sr.update(image_size=paired["image_size"], sequence_plan=_paired_plan(paired, media_key))
    ordinary = {media_key: [sr[media_key][0]], "sequence_plan": SequencePlan(has_text=True, has_vision=True)}
    editing = {**ordinary, media_key: sr[media_key]}
    batch = collate_mixed_samples(
        [ordinary, sr, {"sequence_plan": SequencePlan(has_text=True, has_lidar=True)}, editing]
    )
    normalize_vision_batch_inplace(batch, video_key="video", tensor_kwargs_fp32={"dtype": torch.float32})
    assert batch["num_vision_items_per_sample"] == [1, 2, 0, 2]
    media = batch["video"]
    MoTPipelineExecutor._prepare_high_resolution_training_batch(model, batch, batch["sequence_plan"])
    assert batch["video"] is media
    assert batch["vision_tokenizer_resolution"] == [None, "720", "1080", None, None]
    batch[SR_LR_TOKENIZER_RESOLUTION_KEY][1] = "invalid-route"
    with pytest.raises(ValueError, match="no unique checkpoint capability"):
        MoTPipelineExecutor._prepare_high_resolution_training_batch(model, batch, batch["sequence_plan"])

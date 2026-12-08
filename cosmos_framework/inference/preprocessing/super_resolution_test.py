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

"""LR-to-HR media loading and raw-batch items, ported from the legacy ``vision_test.py`` / ``inference_test.py``
(a51298a600c)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from cosmos_framework.data.decoders import torchcodec_video
from cosmos_framework.data.generator.conditioning.data_and_condition import (
    INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY,
)
from cosmos_framework.inference.preprocessing import editing, super_resolution
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleOverrides
from cosmos_framework.inference.preprocessing.resolution_presets import IMAGE_RES_SIZE_INFO
from cosmos_framework.inference.preprocessing.super_resolution import (
    add_super_resolution_items,
    is_lr_to_high_resolution_request,
    load_super_resolution_source,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_super_resolution_source_fits_and_reflection_pads_without_adapter_policy(tmp_path: Path) -> None:
    # 16x12 source: top half black, bottom half white. An 8x8 bucket fits it at 8x6, keeps it at
    # the top, and reflection-pads the last 2 rows like the training ReflectionPadding stage.
    source_pixels = np.zeros((12, 16, 3), dtype=np.uint8)
    source_pixels[6:] = 255
    source = tmp_path / "source.png"
    Image.fromarray(source_pixels).save(source)

    pixels = load_super_resolution_source(  # [C,1,H_target,W_target]
        source,
        expected_width=8,
        expected_height=8,
        target_fps=1.0,
        num_frames=1,
    )

    assert pixels.shape == (3, 1, 8, 8)
    assert torch.all(pixels[..., 0, :] < 0)
    assert torch.all(pixels[..., 5, :] > 0)
    assert torch.equal(pixels[..., 6:, :], pixels[..., 3:5, :].flip(-2))


def test_super_resolution_source_keeps_declared_size_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    Image.fromarray(np.full((4, 8, 3), 255, dtype=np.uint8)).save(source)

    pixels = load_super_resolution_source(  # [C,1,H,W]
        source,
        expected_width=8,
        expected_height=4,
        target_fps=1.0,
        num_frames=1,
    )

    assert pixels.shape == (3, 1, 4, 8)
    assert torch.all(pixels == 1)


def test_super_resolution_source_adapter_requires_planned_source_size(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    Image.fromarray(np.zeros((8, 16, 3), dtype=np.uint8)).save(source)

    with pytest.raises(ValueError, match=r"LR source is 16x8; expected \(32, 16\)"):
        load_super_resolution_source(
            source,
            expected_width=8,
            expected_height=4,
            target_fps=1.0,
            num_frames=1,
            adapter_source_size=(32, 16),
        )


def test_super_resolution_source_applies_explicit_adapter_size(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    Image.fromarray(np.full((8, 16, 3), 255, dtype=np.uint8)).save(source)

    pixels = load_super_resolution_source(  # [C,1,H_target,W_target]
        source,
        expected_width=8,
        expected_height=4,
        target_fps=1.0,
        num_frames=1,
        adapter_source_size=(16, 8),
    )

    assert pixels.shape == (3, 1, 4, 8)
    assert torch.all(pixels == 1)


def test_super_resolution_source_adapter_fits_and_pads_a_padded_bucket(tmp_path: Path) -> None:
    # A 16x8 source in an 8x6 bucket is down-resized to its 8x4 content, which keeps the source aspect
    # ratio, and the last 2 rows are reflection-padded like the bucket's padding rows (960x540 of 960x544).
    source_pixels = np.zeros((8, 16, 3), dtype=np.uint8)
    source_pixels[4:] = 255
    source = tmp_path / "source.png"
    Image.fromarray(source_pixels).save(source)

    pixels = load_super_resolution_source(  # [C,1,H_bucket,W_bucket]
        source,
        expected_width=8,
        expected_height=6,
        target_fps=1.0,
        num_frames=1,
        adapter_source_size=(16, 8),
    )

    assert pixels.shape == (3, 1, 6, 8)
    assert torch.all(pixels[..., 0, :] < 0)
    assert torch.all(pixels[..., 3, :] > 0)
    assert torch.equal(pixels[..., 4:, :], pixels[..., 1:3, :].flip(-2))


def test_super_resolution_source_adapter_rejects_aspect_change(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    Image.fromarray(np.full((12, 16, 3), 255, dtype=np.uint8)).save(source)

    with pytest.raises(ValueError, match="cannot change aspect ratio"):
        load_super_resolution_source(
            source,
            expected_width=8,
            expected_height=4,
            target_fps=1.0,
            num_frames=1,
            adapter_source_size=(16, 12),
        )


def test_super_resolution_source_accepts_webp_images(tmp_path: Path) -> None:
    # The legacy vision.py image extensions gained ".webp" with the SR loader (a51298a600c).
    source = tmp_path / "source.webp"
    Image.fromarray(np.full((4, 8, 3), 255, dtype=np.uint8)).save(source, lossless=True)

    assert super_resolution.probe_super_resolution_source_size(source) == (8, 4)
    pixels = load_super_resolution_source(source, expected_width=8, expected_height=4, target_fps=1.0, num_frames=1)
    assert torch.all(pixels == 1)




@pytest.mark.parametrize("model_mode", ["image2image", "video2video"])
def test_disabled_sr_workflow_does_not_dispatch_lr_to_hr(model_mode: str) -> None:
    sample_args = SimpleNamespace(model_mode=ModelMode(model_mode), lr_resolution="544")
    model_config = SimpleNamespace(high_resolution=SimpleNamespace(sr_workflow="none"))

    assert not is_lr_to_high_resolution_request(sample_args, model_config)


def test_sequence_lr_workflow_dispatches_lr_source() -> None:
    sample_args = SimpleNamespace(lr_resolution="544")
    model_config = SimpleNamespace(high_resolution=SimpleNamespace(sr_workflow="sequence_lr_conditioning"))

    assert is_lr_to_high_resolution_request(sample_args, model_config)


def _hr_sample(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = dict(
        fps=24,
        lr_degradation_profile=None,
        lr_degradation_strength=None,
        lr_resolution=None,
        lr_vision_path=None,
        lr_vision_size=None,
        model_mode=ModelMode.TEXT2VIDEO,
        name="hr",
        num_frames=17,
        num_outputs=1,
        output_dir=None,
        resolution_adapter_plan=None,
        seed=7,
        vision_size=(1920, 1088),
        vision_tokenizer_resolution="1080",
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _unconditioned_batch(sample: SimpleNamespace) -> dict[str, Any]:
    width, height = sample.vision_size
    return {
        "video": [torch.zeros(1, 3, sample.num_frames, height, width)],  # list[[1,3,T,H,W]]
        "image_size": [torch.tensor([[height, width, height, width]], dtype=torch.float32)],  # list[[1,4]]
    }


def test_explicit_route_items_add_tokenizer_metadata_and_release_the_zero_target() -> None:
    sample = _hr_sample()
    out = add_super_resolution_items(
        _unconditioned_batch(sample), sample, tokenizer=SimpleNamespace(), conditioned=False, device="cpu"
    )

    assert out["vision_tokenizer_resolution"] == ["1080"]
    assert out[INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY] == []
    assert "num_vision_items_per_sample" not in out
    assert "sequence_plan" not in out


def test_i2v_sr_items_pair_the_lr_video_before_the_hr_target(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = _hr_sample(
        lr_resolution="720",
        lr_vision_path="lr.mp4",
        lr_vision_size=(32, 16),
        model_mode=ModelMode.IMAGE2VIDEO,
        name="i2v-sr",
    )
    load_lr_source = Mock(return_value=torch.full((3, 17, 16, 32), 0.5))  # [C,T,H_lr,W_lr]
    monkeypatch.setattr(super_resolution, "load_super_resolution_source", load_lr_source)

    out = add_super_resolution_items(
        _unconditioned_batch(sample),
        sample,
        tokenizer=SimpleNamespace(spatial_compression_factor=16),
        conditioned=False,
        device="cpu",
    )

    load_lr_source.assert_called_once_with(
        Path("lr.mp4"),
        expected_width=32,
        expected_height=16,
        target_fps=24.0,
        num_frames=17,
        adapter_source_size=None,
    )
    lr, hr = out["video"]  # vision items [LR, HR]
    assert tuple(lr.shape) == (1, 3, 17, 16, 32)
    assert lr.dtype == torch.bfloat16
    assert torch.all(lr == 0.5)
    assert tuple(hr.shape) == (1, 3, 17, 1088, 1920)
    assert [size.reshape(-1).tolist() for size in out["image_size"]] == [[16, 32, 16, 32], [1088, 1920, 1088, 1920]]
    assert out["num_vision_items_per_sample"] == [2]
    assert out["vision_tokenizer_resolution"] == ["720", "1080"]
    (plan,) = out["sequence_plan"]
    assert plan.condition_frame_indexes_vision == []
    assert plan.share_vision_temporal_positions
    assert plan.vision_spatial_position_scales == [(1088 / 16, 1920 / 32), None]
    assert "sr_lr_pixels" not in out


def test_lr_items_reject_an_input_the_vae_cannot_encode_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = _hr_sample(lr_resolution="720", lr_vision_path="lr.mp4", lr_vision_size=(40, 16))
    monkeypatch.setattr(super_resolution, "load_super_resolution_source", Mock(return_value=torch.zeros(3, 17, 16, 40)))

    with pytest.raises(ValueError, match="LR input size 40x16 must be divisible"):
        add_super_resolution_items(
            _unconditioned_batch(sample),
            sample,
            tokenizer=SimpleNamespace(spatial_compression_factor=16),
            conditioned=False,
            device="cpu",
        )


def test_lr_pixels_must_be_finite_and_normalized() -> None:
    with pytest.raises(ValueError, match=r"normalized to \[-1, 1\]"):
        super_resolution.canonicalize_lr_pixels(torch.full((1, 3, 1, 2, 2), 2.0))
    with pytest.raises(ValueError, match=r"shape \[1,3,T,H,W\]"):
        super_resolution.canonicalize_lr_pixels(torch.zeros(3, 1, 2, 2))


# legacy: projects/cosmos3/cosmos3/unit_tests/test_high_resolution_workflow.py (a51298a600c), the inference half: the
# LR loaders and the request build against the published settings (an OmegaConf mapping, as the runner passes it).
def _settings(*capabilities: dict[str, Any]) -> Any:
    return OmegaConf.create(
        {
            "resolution": "480",
            "action_gen": False,
            "sound_gen": False,
            "video_temporal_causal": False,
            "vlm_config": {"model_name": "Qwen/Qwen3-VL-8B-Instruct"},
            "tokenizer": {
                "temporal_compression_factor": 4,
                "encode_chunk_frames": {"272": 8, "480": 8, "544": 8, "1080": 8},
            },
            "rectified_flow_inference_config": {"shift": 5.0},
            "high_resolution": {
                "enabled": bool(capabilities),
                "inference_capabilities_enabled": bool(capabilities),
                "sr_workflow": "sequence_lr_conditioning" if capabilities else "none",
                "capabilities": list(capabilities),
            },
        }
    )


def _capability(modality: str, num_frames: int, *, lr_resolution: str = "480") -> dict[str, Any]:
    return {
        "modality": modality,
        "hr_resolution": "1080",
        "num_frames": num_frames,
        "tokenizer_resolution": "1080",
        "lr_resolution": lr_resolution,
    }


@pytest.mark.parametrize(("lr_resolution", "scale"), (("544", 2), ("272", 4)))
@pytest.mark.parametrize(
    ("model_mode", "num_frames", "extension"),
    ((ModelMode.IMAGE2IMAGE, 1, ".png"), (ModelMode.VIDEO2VIDEO, 17, ".mp4")),
)
def test_supplied_sr_requests_resolve_exact_2x_and_4x_image_and_video_sizes(
    tmp_path: Path, lr_resolution: str, scale: int, model_mode: ModelMode, num_frames: int, extension: str
) -> None:
    lr_source = tmp_path / f"lr{extension}"
    lr_source.touch()
    sample = OmniSampleOverrides.model_validate(
        {
            "name": f"{scale}x_{model_mode.value}",
            "output_dir": tmp_path,
            "model_mode": model_mode,
            "resolution": "1080",
            "aspect_ratio": "16,9",
            "num_frames": num_frames,
            "lr_vision_path": str(lr_source),
        }
    ).build_sample(model_config=_settings(_capability(model_mode.value, num_frames, lr_resolution=lr_resolution)))

    assert sample.vision_size == IMAGE_RES_SIZE_INFO["1080"]["16,9"]
    assert sample.lr_vision_size == IMAGE_RES_SIZE_INFO[lr_resolution]["16,9"]
    assert tuple(value * scale for value in sample.lr_vision_size) == sample.vision_size
    assert sample.lr_resolution == lr_resolution
    assert sample.vision_tokenizer_resolution == "1080"
    assert sample.shift == 5.0


@pytest.mark.parametrize("resolution", ("272", "544"))
def test_sr_input_resolution_families_require_an_explicit_checkpoint_capability(
    tmp_path: Path, resolution: str
) -> None:
    with pytest.raises(ValueError, match="requires an enabled high-resolution checkpoint capability"):
        OmniSampleOverrides.model_validate(
            {
                "name": f"legacy_{resolution}",
                "output_dir": tmp_path,
                "model_mode": ModelMode.TEXT2IMAGE,
                "resolution": resolution,
                "aspect_ratio": "16,9",
            }
        ).build_sample(model_config=_settings())


@pytest.mark.parametrize(
    ("model_mode", "num_frames"),
    [
        (ModelMode.TEXT2IMAGE, 1),
        (ModelMode.TEXT2VIDEO, 17),
        (ModelMode.IMAGE2IMAGE, 1),
        (ModelMode.IMAGE2VIDEO, 17),
        (ModelMode.VIDEO2VIDEO, 17),
    ],
)
def test_lr_to_hr_args_take_a_supplied_lr_for_every_modality(
    tmp_path: Path, model_mode: ModelMode, num_frames: int
) -> None:
    fields: dict[str, object] = {
        "name": "sample",
        "output_dir": tmp_path,
        "model_mode": model_mode,
        "resolution": "1080",
        "aspect_ratio": "16,9",
        "num_frames": num_frames,
    }
    if model_mode == ModelMode.IMAGE2VIDEO:
        source_image = tmp_path / "source.png"
        source_image.touch()
        fields["vision_path"] = str(source_image)
    settings = _settings(_capability(model_mode.value, num_frames))
    with pytest.raises(ValueError, match="SR requires lr_vision_path"):
        OmniSampleOverrides.model_validate(fields).build_sample(model_config=settings)

    lr_source = tmp_path / ("lr.png" if num_frames == 1 else "lr.mp4")
    lr_source.touch()
    sample = OmniSampleOverrides.model_validate(fields | {"lr_vision_path": str(lr_source)}).build_sample(
        model_config=settings
    )

    assert sample.lr_resolution == "480"
    assert sample.lr_vision_size == (832, 480)
    assert sample.vision_tokenizer_resolution == "1080"
    assert sample.lr_vision_path == lr_source
    if model_mode == ModelMode.IMAGE2VIDEO:
        assert sample.vision_path == Path(str(fields["vision_path"]))
        assert sample.condition_frame_indexes_vision == [0]


def test_lr_request_fields_require_an_lr_to_hr_capability(tmp_path: Path) -> None:
    lr_path = tmp_path / "lr.png"
    lr_path.touch()

    with pytest.raises(ValueError, match="require an exact LR-to-HR checkpoint capability"):
        OmniSampleOverrides.model_validate(
            {
                "name": "legacy_with_lr",
                "output_dir": tmp_path,
                "model_mode": ModelMode.TEXT2IMAGE,
                "resolution": "480",
                "aspect_ratio": "16,9",
                "lr_vision_path": str(lr_path),
            }
        ).build_sample(model_config=_settings())


def test_native_lr_image_loader_preserves_pixels_and_fits_size_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "lr.png"
    Image.new("RGB", (4, 2), color=(0, 127, 255)).save(path)

    pixels = load_super_resolution_source(path, expected_width=4, expected_height=2, target_fps=24.0, num_frames=1)

    assert tuple(pixels.shape) == (3, 1, 2, 4)
    assert torch.allclose(pixels[:, 0, 0, 0].float(), torch.tensor([-1.0, -1.0 / 255.0, 1.0]), atol=1e-3, rtol=0.0)
    # Without an adapter plan, a mismatched source is resized to fit and padded at the bottom/right.
    fitted = load_super_resolution_source(path, expected_width=8, expected_height=4, target_fps=24.0, num_frames=1)
    assert tuple(fitted.shape) == (3, 1, 4, 8)
    padded = load_super_resolution_source(path, expected_width=4, expected_height=4, target_fps=24.0, num_frames=1)
    assert tuple(padded.shape) == (3, 1, 4, 4)
    # The 2-row pad equals the content height, so it falls back to edge padding like training.
    assert torch.equal(padded[:, :, 2:], padded[:, :, 1:2].expand(-1, -1, 2, -1))
    assert torch.allclose(
        fitted[:, 0].float().mean(dim=(-2, -1)), torch.tensor([-1.0, -1.0 / 255.0, 1.0]), atol=1e-2, rtol=0.0
    )


def test_native_lr_video_loader_uses_exact_timeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "lr.mp4"
    path.touch()
    metadata = SimpleNamespace(average_fps=30.0, width=4, height=2, num_frames=10)
    requested_indices = [0, 3, 6, 9]
    decoded = torch.zeros(4, 3, 2, 4, dtype=torch.uint8)  # [T,C,H,W]

    def probe_on_cpu(*_args: object, **_kwargs: object) -> object:
        assert str(torch.get_default_device()) == "cpu"
        return metadata

    def decode_on_cpu(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, None]:
        assert str(torch.get_default_device()) == "cpu"
        return decoded, None

    align = Mock(return_value=requested_indices)
    decode = Mock(side_effect=decode_on_cpu)
    monkeypatch.setattr(torchcodec_video, "probe_video", Mock(side_effect=probe_on_cpu))
    monkeypatch.setattr(editing, "aligned_frame_indices", align)
    monkeypatch.setattr(torchcodec_video, "decode_frames_tchw_uint8", decode)

    with torch.device("meta"):
        pixels = load_super_resolution_source(  # [C,T,H,W]
            path, expected_width=4, expected_height=2, target_fps=10.0, num_frames=4
        )

    assert tuple(pixels.shape) == (3, 4, 2, 4)
    align.assert_called_once_with(metadata, target_fps=10.0, num_frames=4)
    decode.assert_called_once_with(path, requested_indices, num_threads=4, device="cpu")


def test_native_lr_video_loader_rejects_timeline_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "lr.mp4"
    path.touch()
    decode = Mock(side_effect=AssertionError("decode must not run"))
    monkeypatch.setattr(torchcodec_video, "decode_frames_tchw_uint8", decode)
    monkeypatch.setattr(
        torchcodec_video,
        "probe_video",
        Mock(return_value=SimpleNamespace(average_fps=30.0, width=4, height=2, num_frames=9)),
    )
    with pytest.raises(ValueError, match="without repeating frames"):
        load_super_resolution_source(path, expected_width=4, expected_height=2, target_fps=10.0, num_frames=4)

    monkeypatch.setattr(
        torchcodec_video,
        "probe_video",
        Mock(return_value=SimpleNamespace(average_fps=10.0, width=4, height=2, num_frames=20)),
    )
    monkeypatch.setattr(editing, "aligned_frame_indices", Mock(return_value=[0, 0, 1, 1]))
    with pytest.raises(ValueError, match="distinct frames"):
        load_super_resolution_source(path, expected_width=4, expected_height=2, target_fps=20.0, num_frames=4)
    decode.assert_not_called()


# legacy: inference_test.py::test_explicit_route_sample_data_rejects_size_not_divisible_by_vae_factor (a51298a600c)
def test_hr_output_size_must_be_vae_aligned() -> None:
    super_resolution.require_vae_aligned_size((1920, 1088), 16, name="HR output")
    with pytest.raises(ValueError, match="HR output size 1920x1080 must be divisible by the VAE spatial compression"):
        super_resolution.require_vae_aligned_size((1920, 1080), 16, name="HR output")
    with pytest.raises(ValueError, match="LR input size 960x540 must be divisible"):
        super_resolution.require_vae_aligned_size((960, 540), 16, name="LR input")

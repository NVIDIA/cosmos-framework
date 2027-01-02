# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

from cosmos_framework.callbacks.low_precision import LowPrecisionCallback
from cosmos_framework.data.reasoner.processors.uint8_pixels import (
    PIXEL_NORMALIZATION_SUFFIX,
    decode_pixel_normalization,
    encode_pixel_normalization,
    normalize_pixel_rows,
    processor_pixel_normalization,
    quantize_pixel_rows,
)
from cosmos_framework.trainer.pipelines.reasoner import executor as executor_module

# Qwen3-VL's processors normalize with 0.5; the processors' own defaults use per-channel CLIP constants.
_QWEN3_VL = {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}


def _image(processor: Any, **kwargs: Any) -> torch.Tensor:
    image = torch.randint(0, 256, (3, 117, 83), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    return processor(images=[image], return_tensors="pt", **kwargs)["pixel_values"]


def _video(processor: Any, **kwargs: Any) -> torch.Tensor:
    video = torch.randint(0, 256, (4, 3, 64, 96), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    return processor(videos=[video], return_tensors="pt", do_sample_frames=False, do_resize=False, **kwargs)[
        "pixel_values_videos"
    ]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("constants", [{}, _QWEN3_VL], ids=["clip", "qwen3_vl"])
@pytest.mark.parametrize("media", [(Qwen2VLImageProcessorFast, _image), (Qwen3VLVideoProcessor, _video)])
def test_processor_pixels_round_trip_through_uint8_levels(media: tuple[Any, Any], constants: dict[str, Any]) -> None:
    processor_class, process = media
    processor = processor_class(**constants)
    normalization = processor_pixel_normalization(processor)  # [2,C]
    rows = process(processor)  # [N,D] float32
    levels = quantize_pixel_rows(rows, normalization)
    # The levels are the processor's own resized uint8 pixels, and normalizing them again gives its output exactly.
    assert levels.dtype == torch.uint8
    assert torch.equal(levels.to(torch.float32), process(processor, do_rescale=False, do_normalize=False))
    assert torch.equal(normalize_pixel_rows(levels, normalization, torch.float32), rows)
    assert torch.equal(normalize_pixel_rows(levels, normalization, torch.bfloat16), rows.to(torch.bfloat16))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("media", [(Qwen2VLImageProcessorFast, _image), (Qwen3VLVideoProcessor, _video)])
def test_scalar_processor_statistics_apply_to_every_channel(media: tuple[Any, Any]) -> None:
    processor_class, process = media
    processor = processor_class(image_mean=0.5, image_std=0.5)
    normalization = processor_pixel_normalization(processor)  # [2,1]: one statistic for the whole row
    assert normalization.shape == (2, 1)
    rows = process(processor)
    levels = quantize_pixel_rows(rows, normalization)
    assert torch.equal(normalize_pixel_rows(levels, normalization, torch.float32), rows)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "constants",
    [{"image_mean": 0.5, "image_std": [0.4, 0.5, 0.6]}, {"image_mean": [0.4, 0.5, 0.6], "image_std": 0.5}],
    ids=["scalar_mean", "scalar_std"],
)
def test_a_scalar_statistic_broadcasts_beside_a_per_channel_one(constants: dict[str, Any]) -> None:
    processor = Qwen2VLImageProcessorFast(**constants)
    normalization = processor_pixel_normalization(processor)
    assert normalization.shape == (2, 3)
    rows = _image(processor)
    levels = quantize_pixel_rows(rows, normalization)
    assert torch.equal(normalize_pixel_rows(levels, normalization, torch.float32), rows)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("phase", ["training", "validation"])
def test_the_low_precision_callback_leaves_the_normalization_exact(phase: str) -> None:
    # Per-channel CLIP statistics are not bf16 values: the callback, which casts every floating batch tensor before
    # the executor runs, must not round them, or the normalized pixels change.
    processor = Qwen2VLImageProcessorFast()
    normalization = processor_pixel_normalization(processor)
    assert not torch.equal(normalization.to(torch.bfloat16).float(), normalization)
    rows = _image(processor)
    batch = {
        "pixel_values": quantize_pixel_rows(rows, normalization),
        "pixel_values" + PIXEL_NORMALIZATION_SUFFIX: encode_pixel_normalization(normalization),
    }
    callback = LowPrecisionCallback(None, None, update_iter=1)  # type: ignore[arg-type]
    model = SimpleNamespace(precision=torch.bfloat16)
    callback.on_train_start(model)  # type: ignore[arg-type]
    if phase == "training":
        callback.on_training_step_start(model, batch)  # type: ignore[arg-type]
    else:
        callback.on_validation_step_start(model, batch)  # type: ignore[arg-type]
    executor = SimpleNamespace(pipeline=SimpleNamespace(precision=torch.bfloat16))
    executor_module._normalize_uint8_pixels(executor, batch)  # type: ignore[arg-type]
    assert torch.equal(batch["pixel_values"], rows.to(torch.bfloat16))


@pytest.mark.L0
@pytest.mark.CPU
def test_the_normalization_encoding_is_exact() -> None:
    normalization = processor_pixel_normalization(Qwen2VLImageProcessorFast())
    encoded = encode_pixel_normalization(normalization)
    assert encoded.dtype == torch.int32 and not encoded.is_floating_point()
    assert torch.equal(decode_pixel_normalization(encoded), normalization)
    with pytest.raises(ValueError, match="int32"):
        decode_pixel_normalization(normalization)


@pytest.mark.L0
@pytest.mark.CPU
def test_values_that_are_not_levels_are_refused() -> None:
    processor = Qwen2VLImageProcessorFast(**_QWEN3_VL)
    normalization = processor_pixel_normalization(processor)
    rows = _image(processor)
    shifted = rows.clone()
    shifted[3, 5] += 1e-3
    with pytest.raises(ValueError, match="not uint8 levels"):
        quantize_pixel_rows(shifted, normalization)
    with pytest.raises(ValueError, match="float32"):
        quantize_pixel_rows(rows.to(torch.bfloat16), normalization)


@pytest.mark.L0
@pytest.mark.CPU
def test_a_processor_that_does_not_normalize_is_refused() -> None:
    with pytest.raises(ValueError, match="rescales and normalizes"):
        processor_pixel_normalization(Qwen2VLImageProcessorFast(do_normalize=False))


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("constants", [{}, _QWEN3_VL], ids=["clip", "qwen3_vl"])
def test_device_normalization_matches_the_processor(constants: dict[str, Any]) -> None:
    processor = Qwen3VLVideoProcessor(**constants)
    normalization = processor_pixel_normalization(processor)
    rows = _video(processor)
    levels = quantize_pixel_rows(rows, normalization).cuda()
    assert torch.equal(normalize_pixel_rows(levels, normalization, torch.float32).cpu(), rows)
    assert torch.equal(normalize_pixel_rows(levels, normalization, torch.bfloat16).cpu(), rows.to(torch.bfloat16))

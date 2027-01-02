# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Keep processed pixel rows as their uint8 source values, and normalize them again on the device.

A Hugging Face image or video processor resizes uint8 pixels and then, with ``do_rescale`` and ``do_normalize``,
computes ``(x - mean / rescale_factor) / (std / rescale_factor)`` in float32 (``_fuse_mean_std_and_rescale_factor``
followed by ``normalize``). Each float32 value therefore stands for one uint8 level, a quarter of its bytes. A data
worker recovers the levels (:func:`quantize_pixel_rows`) and checks that normalizing them again gives back every
float32 value bit for bit, then the trainer normalizes them on the device with the same float32 operations
(:func:`normalize_pixel_rows`), so the model receives the values the processor computed.

Pixel rows are ``[N_patch, C * T * P * P]``, channel-major within a row, so channel ``c`` owns the ``c``-th
contiguous block of each row. A processor with scalar statistics has one "channel" covering the whole row.

A batch carries the normalization as the int32 bit pattern of its float32 values (:func:`encode_pixel_normalization`):
the low-precision callback casts every floating batch tensor to the model's precision before the executor runs,
which would round per-channel statistics, and it leaves integer tensors alone.
"""

from __future__ import annotations

from typing import Any

import torch

# A batch carries the normalization of its uint8 pixel key ``k`` under ``k + PIXEL_NORMALIZATION_SUFFIX``, encoded.
PIXEL_NORMALIZATION_SUFFIX = "_uint8_normalization"
# Largest float32 temporary one normalization chunk allocates.
_CHUNK_BYTES = 256 * 2**20


def processor_pixel_normalization(processor: Any) -> torch.Tensor:  # [2,C] float32
    """The mean (row 0) and std (row 1) per channel, in uint8 units, that ``processor`` normalizes its pixels with.

    Computed as the processor fuses its rescale into its normalization, so they reproduce its float32 output.

    Raises:
        ValueError: The processor does not both rescale and normalize, so its output is not one value per level.
    """
    if not (getattr(processor, "do_rescale", False) and getattr(processor, "do_normalize", False)):
        raise ValueError(
            f"uint8 host pixels need a processor that rescales and normalizes; {type(processor).__name__} has "
            f"do_rescale={getattr(processor, 'do_rescale', None)}, do_normalize={getattr(processor, 'do_normalize', None)}"
        )
    scale = 1.0 / float(processor.rescale_factor)
    # As the processor fuses them. A scalar statistic applies to every channel: on its own it is one "channel" here,
    # and beside a per-channel one it broadcasts to that one's channels, as the processor broadcasts it.
    mean = (torch.tensor(processor.image_mean) * scale).reshape(-1)  # [1] or [C]
    std = (torch.tensor(processor.image_std) * scale).reshape(-1)  # [1] or [C]
    channels = max(mean.numel(), std.numel())
    if mean.dtype != torch.float32 or std.dtype != torch.float32 or {mean.numel(), std.numel()} - {1, channels}:
        raise ValueError(f"Expected float32 mean and std that broadcast to one channel count, got {mean!r}, {std!r}")
    return torch.stack([mean.expand(channels), std.expand(channels)])  # [2,C]


def encode_pixel_normalization(normalization: torch.Tensor) -> torch.Tensor:  # [2,C] int32
    """The float32 normalization as its int32 bit pattern, which batch-wide dtype casts leave unchanged."""
    if normalization.dtype != torch.float32:
        raise ValueError(f"Expected a float32 normalization, got {normalization.dtype}")
    return normalization.clone().view(torch.int32)


def decode_pixel_normalization(encoded: torch.Tensor) -> torch.Tensor:  # [2,C] float32
    """The float32 normalization an :func:`encode_pixel_normalization` bit pattern holds, exactly."""
    if encoded.dtype != torch.int32:
        raise ValueError(f"Expected an int32-encoded normalization, got {encoded.dtype}")
    return encoded.view(torch.float32)


def _chunk_rows(width: int) -> int:
    return max(1, _CHUNK_BYTES // (4 * width))


def _normalized(levels: torch.Tensor, normalization: torch.Tensor) -> torch.Tensor:  # [n,D] float32
    """Normalize uint8 rows ``[n,D]`` in float32, as the processor does."""
    channels = normalization.shape[1]
    mean = normalization[0].view(1, channels, 1)  # [1,C,1]
    std = normalization[1].view(1, channels, 1)  # [1,C,1]
    values = levels.to(torch.float32).view(levels.shape[0], channels, -1)  # [n,C,D/C]
    return ((values - mean) / std).view(levels.shape)


def quantize_pixel_rows(rows: torch.Tensor, normalization: torch.Tensor) -> torch.Tensor:  # [N,D] uint8
    """The uint8 levels of the processor's float32 pixel rows ``[N,D]``.

    Raises:
        ValueError: The rows are not float32, their width does not split into the normalization's channels, or a
            value is not the normalization of a uint8 level (the levels would not reproduce it exactly).
    """
    if rows.dtype != torch.float32 or rows.ndim != 2:
        raise ValueError(f"uint8 host pixels need the processor's float32 [N,D] rows, got {rows.dtype} {rows.shape}")
    channels = normalization.shape[1]
    if rows.shape[1] % channels:
        raise ValueError(f"Pixel rows of width {rows.shape[1]} do not split into {channels} channels")
    mean = normalization[0].view(1, channels, 1)  # [1,C,1]
    std = normalization[1].view(1, channels, 1)  # [1,C,1]
    levels = torch.empty(rows.shape, dtype=torch.uint8)  # [N,D]
    step = _chunk_rows(rows.shape[1])
    for start in range(0, rows.shape[0], step):
        chunk = rows[start : start + step]  # [n,D]
        estimate = (chunk.view(chunk.shape[0], channels, -1) * std + mean).round_().clamp_(0, 255)  # [n,C,D/C]
        levels[start : start + step] = estimate.view(chunk.shape).to(torch.uint8)
        if not torch.equal(_normalized(levels[start : start + step], normalization), chunk):
            raise ValueError(
                "Processed pixels are not uint8 levels under the processor's normalization, so uint8 host pixels "
                "would change them; set the loader's host_pixel_dtype to the model precision instead"
            )
    return levels


def normalize_pixel_rows(levels: torch.Tensor, normalization: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Normalize uint8 pixel rows ``[N,D]`` where they are, in float32 chunks, and return them in ``dtype``.

    Gives the processor's float32 values, rounded to ``dtype`` once, as the model would round them itself.
    """
    if levels.dtype != torch.uint8 or levels.ndim != 2:
        raise ValueError(f"Expected uint8 [N,D] pixel rows, got {levels.dtype} {levels.shape}")
    normalization = normalization.to(device=levels.device, dtype=torch.float32)
    output = torch.empty(levels.shape, dtype=dtype, device=levels.device)  # [N,D]
    step = _chunk_rows(levels.shape[1])
    for start in range(0, levels.shape[0], step):
        output[start : start + step] = _normalized(levels[start : start + step], normalization)
    return output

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

"""Shared TokenBench metric helpers.

This module implements the TokenBench metric semantics used by both online
validation and the offline evaluation CLI:

- input videos are first quantized to uint8-valued pixels
- PSNR is computed once per clip from one global MSE
- SSIM matches skimage defaults (7x7 uniform window, sample covariance)
- LPIPS uses the official ``lpips`` package with a VGG backbone
- dataset aggregation is video-weighted (one scalar per clip)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from cosmos_framework.evaluation.tokenizer.visual.lpips_cache import construct_with_shared_cache_warmup
from cosmos_framework.runtime.backends.precision import metric_compute_autocast

TokenBenchMetricSummary = dict[str, float | int]
TokenBenchMetricPayload = dict[str, TokenBenchMetricSummary]

_UINT8_MAX_F = 255.0
_FLOAT32_EPS = float(np.finfo(np.float32).eps)
_LPIPS_MODELS: dict[str, Any] = {}


@dataclass(slots=True)
class TokenBenchVideoMetrics:
    """One scalar TokenBench metric tuple for a single clip."""

    psnr: float
    ssim: float
    lpips: float | None


def is_tokenbench_task(task_type: str) -> bool:
    """Return whether a task uses TokenBench metric semantics."""
    return task_type.startswith("tokenbench_")


def _ensure_video_tensor(video: torch.Tensor) -> torch.Tensor:
    """Normalize a tensor to ``[T,C,H,W]`` video layout."""
    if video.ndim == 3:
        video = video.unsqueeze(0)  # [T,C,H,W]
    if video.ndim != 4:
        raise ValueError(f"Expected a video tensor with 3 or 4 dims, got shape {tuple(video.shape)}")
    return video


def restore_tokenbench_video_shape(
    video: torch.Tensor,
    original_shape: torch.Tensor | tuple[int, int, int] | list[int],
) -> torch.Tensor:
    """Slice a padded TokenBench video back to its original ``(T, H, W)`` shape."""
    video_tensor = _ensure_video_tensor(video)  # [T,C,H,W]
    shape_tensor = torch.as_tensor(original_shape, dtype=torch.int64, device=video_tensor.device).reshape(-1)  # [3]
    if shape_tensor.numel() != 3:
        raise ValueError(f"Expected TokenBench original shape with 3 values, got {tuple(shape_tensor.tolist())}")

    original_time = int(shape_tensor[0].item())
    original_height = int(shape_tensor[1].item())
    original_width = int(shape_tensor[2].item())
    return video_tensor[:original_time, :, :original_height, :original_width].contiguous()  # [T0,C,H0,W0]


def restore_tokenbench_batch_shapes(
    videos: list[torch.Tensor],
    original_shapes: torch.Tensor | None,
) -> list[torch.Tensor]:
    """Restore one list of padded TokenBench videos to their recorded shapes."""
    if original_shapes is None or len(videos) == 0:
        return videos

    shape_tensor = torch.as_tensor(original_shapes, dtype=torch.int64).reshape(-1, 3)  # [B,3]
    if len(videos) % int(shape_tensor.shape[0]) != 0:
        raise ValueError(
            "TokenBench video count must be a multiple of the number of recorded shapes, "
            f"got {len(videos)} videos and {int(shape_tensor.shape[0])} shapes."
        )

    repeat_factor = len(videos) // int(shape_tensor.shape[0])
    expanded_shapes = shape_tensor.repeat((repeat_factor, 1))  # [B*,3]
    return [restore_tokenbench_video_shape(video, expanded_shapes[index]) for index, video in enumerate(videos)]


def quantize_tokenbench_video(video: torch.Tensor) -> torch.Tensor:
    """Quantize a ``[-1, 1]`` video tensor to uint8 TokenBench pixels.

    Args:
        video: [T,C,H,W] or [C,H,W] tensor in ``[-1, 1]``.

    Returns:
        Quantized uint8 tensor with shape ``[T,C,H,W]``.
    """
    video = _ensure_video_tensor(video)  # [T,C,H,W]
    video_float = video.clamp(-1.0, 1.0).to(torch.float32)  # [T,C,H,W]
    video_uint8 = ((video_float + 1.0) * 0.5 * _UINT8_MAX_F + 0.5).clamp(0.0, _UINT8_MAX_F).to(torch.uint8)  # [T,C,H,W]
    return video_uint8


def _uint8_video_to_numpy_thwc(video_uint8: torch.Tensor) -> np.ndarray:
    """Convert a uint8 TokenBench video to official ``[T,H,W,C]`` float32 pixels."""
    video = _ensure_video_tensor(video_uint8)  # [T,C,H,W]
    video_thwc = video.permute(0, 2, 3, 1).contiguous()  # [T,H,W,C]
    return video_thwc.cpu().numpy().astype(np.float32, copy=False)


def _official_tokenbench_psnr(input0: np.ndarray, input1: np.ndarray) -> float:
    """Compute the official TokenBench PSNR on ``[...,H,W,C]`` float32 pixels."""
    if input0.shape != input1.shape:
        raise ValueError(
            f"Expected matching TokenBench video shapes, got {tuple(input0.shape)} and {tuple(input1.shape)}"
        )

    mse = ((input0 - input1) ** 2).mean()
    psnr = 20.0 * np.log10(_UINT8_MAX_F / (np.sqrt(mse) + _FLOAT32_EPS))
    return float(psnr.item())


def compute_tokenbench_clip_psnr(original_uint8: torch.Tensor, reconstructed_uint8: torch.Tensor) -> float:
    """Compute official-style TokenBench PSNR for one quantized clip."""
    original_pixels = _uint8_video_to_numpy_thwc(original_uint8)
    reconstructed_pixels = _uint8_video_to_numpy_thwc(reconstructed_uint8)
    return _official_tokenbench_psnr(original_pixels, reconstructed_pixels)


def compute_tokenbench_video_ssim(original_uint8: torch.Tensor, reconstructed_uint8: torch.Tensor) -> float:
    """Compute TokenBench SSIM for one quantized clip."""
    from concurrent.futures import ThreadPoolExecutor

    from skimage.metrics import structural_similarity as skimage_ssim

    original_pixels = _uint8_video_to_numpy_thwc(original_uint8)
    reconstructed_pixels = _uint8_video_to_numpy_thwc(reconstructed_uint8)
    if original_pixels.shape != reconstructed_pixels.shape:
        raise ValueError(
            f"Expected matching TokenBench video shapes, got {tuple(original_pixels.shape)} and {tuple(reconstructed_pixels.shape)}"
        )

    if original_pixels.ndim == 3:
        original_pixels = np.array([original_pixels])
        reconstructed_pixels = np.array([reconstructed_pixels])

    def compute_ssim(pair: tuple[np.ndarray, np.ndarray]) -> float:
        one_image0, one_image1 = pair
        return float(
            skimage_ssim(
                one_image0,
                one_image1,
                data_range=_UINT8_MAX_F,
                multichannel=True,
                channel_axis=-1,
            )
        )

    with ThreadPoolExecutor() as executor:
        ssim_values = list(executor.map(compute_ssim, zip(original_pixels, reconstructed_pixels)))
    return float(np.mean(ssim_values))


def _construct_tokenbench_lpips_model(device: torch.device) -> Any:
    """Build the TokenBench LPIPS model on one process."""
    import lpips

    model = lpips.LPIPS(net="vgg").to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def get_tokenbench_lpips_model(device: torch.device) -> Any:
    """Return one cached LPIPS VGG model per process and device."""
    device_key = str(device)
    cached_model = _LPIPS_MODELS.get(device_key)
    if cached_model is not None:
        return cached_model

    model = construct_with_shared_cache_warmup(
        "tokenbench_lpips_vgg_v1",
        lambda: _construct_tokenbench_lpips_model(device),
        required_cache_filenames=("vgg16-397923af.pth",),
    )

    _LPIPS_MODELS[device_key] = model
    return model


@torch.no_grad()
def compute_tokenbench_video_lpips(
    original_uint8: torch.Tensor,
    reconstructed_uint8: torch.Tensor,
    device: torch.device,
) -> float:
    """Compute TokenBench LPIPS for one quantized clip."""
    lpips_model = get_tokenbench_lpips_model(device)
    original_pixels = _uint8_video_to_numpy_thwc(original_uint8)
    reconstructed_pixels = _uint8_video_to_numpy_thwc(reconstructed_uint8)
    if original_pixels.shape != reconstructed_pixels.shape:
        raise ValueError(
            f"Expected matching TokenBench video shapes, got {tuple(original_pixels.shape)} and {tuple(reconstructed_pixels.shape)}"
        )
    if original_pixels.ndim == 3:
        original_pixels = np.array([original_pixels])
        reconstructed_pixels = np.array([reconstructed_pixels])

    original_lpips = torch.from_numpy(2.0 * (original_pixels / _UINT8_MAX_F - 0.5)).to(torch.float32)  # [T,H,W,C]
    reconstructed_lpips = torch.from_numpy(2.0 * (reconstructed_pixels / _UINT8_MAX_F - 0.5)).to(
        torch.float32
    )  # [T,H,W,C]
    original_lpips = original_lpips.permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
    reconstructed_lpips = reconstructed_lpips.permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
    frame_distances: list[float] = []
    with metric_compute_autocast(device):
        for frame_idx in range(original_lpips.shape[0]):
            distance = lpips_model(  # [1,1,1,1] or [1]
                original_lpips[frame_idx : frame_idx + 1].to(device=device),  # [1,C,H,W]
                reconstructed_lpips[frame_idx : frame_idx + 1].to(device=device),  # [1,C,H,W]
            )
            frame_distances.append(float(distance.reshape(-1)[0].item()))
    return sum(frame_distances) / len(frame_distances)


@torch.no_grad()
def compute_tokenbench_frame_lpips_trace(
    original_video: torch.Tensor,
    reconstructed_video: torch.Tensor,
    device: torch.device,
) -> list[float]:
    """Compute one TokenBench LPIPS value per frame for diagnostics."""
    lpips_model = get_tokenbench_lpips_model(device)
    original_uint8 = quantize_tokenbench_video(original_video)  # [T,C,H,W]
    reconstructed_uint8 = quantize_tokenbench_video(reconstructed_video)  # [T,C,H,W]
    if original_uint8.shape != reconstructed_uint8.shape:
        raise ValueError(
            f"Expected matching TokenBench video shapes, got {tuple(original_uint8.shape)} and {tuple(reconstructed_uint8.shape)}"
        )

    original_pixels = _uint8_video_to_numpy_thwc(original_uint8)  # [T,H,W,C]
    reconstructed_pixels = _uint8_video_to_numpy_thwc(reconstructed_uint8)  # [T,H,W,C]
    original_lpips = torch.from_numpy(2.0 * (original_pixels / _UINT8_MAX_F - 0.5)).to(torch.float32)  # [T,H,W,C]
    reconstructed_lpips = torch.from_numpy(2.0 * (reconstructed_pixels / _UINT8_MAX_F - 0.5)).to(
        torch.float32
    )  # [T,H,W,C]
    original_lpips = original_lpips.permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
    reconstructed_lpips = reconstructed_lpips.permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]

    frame_distances: list[float] = []
    with metric_compute_autocast(device):
        for frame_idx in range(original_lpips.shape[0]):
            distance = lpips_model(  # [1,1,1,1] or [1]
                original_lpips[frame_idx : frame_idx + 1].to(device=device),  # [1,C,H,W]
                reconstructed_lpips[frame_idx : frame_idx + 1].to(device=device),  # [1,C,H,W]
            )
            frame_distances.append(float(distance.reshape(-1)[0].item()))
    return frame_distances


def compute_tokenbench_video_metrics(
    original_video: torch.Tensor,
    reconstructed_video: torch.Tensor,
    device: torch.device,
    *,
    compute_lpips: bool = True,
) -> TokenBenchVideoMetrics:
    """Compute TokenBench metrics for one ``[-1, 1]`` video pair."""
    original_uint8 = quantize_tokenbench_video(original_video)  # [T,C,H,W]
    reconstructed_uint8 = quantize_tokenbench_video(reconstructed_video)  # [T,C,H,W]
    if original_uint8.shape != reconstructed_uint8.shape:
        raise ValueError(
            f"Expected matching TokenBench video shapes, got {tuple(original_uint8.shape)} and {tuple(reconstructed_uint8.shape)}"
        )

    psnr = compute_tokenbench_clip_psnr(original_uint8, reconstructed_uint8)
    ssim = compute_tokenbench_video_ssim(original_uint8, reconstructed_uint8)
    lpips = (
        compute_tokenbench_video_lpips(original_uint8, reconstructed_uint8, device=device) if compute_lpips else None
    )
    return TokenBenchVideoMetrics(psnr=psnr, ssim=ssim, lpips=lpips)


def summarize_tokenbench_video_metrics(
    original_video: torch.Tensor,
    reconstructed_video: torch.Tensor,
    device: torch.device,
    *,
    compute_lpips: bool = True,
) -> TokenBenchMetricPayload:
    """Return one-video TokenBench metrics as ``{sum, count}`` payloads."""
    metrics = compute_tokenbench_video_metrics(
        original_video=original_video,
        reconstructed_video=reconstructed_video,
        device=device,
        compute_lpips=compute_lpips,
    )
    payload: TokenBenchMetricPayload = {
        "psnr": {"sum": metrics.psnr, "count": 1},
        "ssim": {"sum": metrics.ssim, "count": 1},
    }
    if metrics.lpips is not None:
        payload["lpips"] = {"sum": metrics.lpips, "count": 1}
    return payload


def summarize_tokenbench_batch_metrics(
    original_videos: list[torch.Tensor],
    reconstructed_videos: list[torch.Tensor],
    device: torch.device,
    *,
    compute_lpips: bool = True,
) -> TokenBenchMetricPayload:
    """Return TokenBench ``{sum, count}`` payloads for a list of video pairs."""
    if len(original_videos) != len(reconstructed_videos):
        raise ValueError(
            f"Expected the same number of TokenBench originals and reconstructions, got {len(original_videos)} and {len(reconstructed_videos)}"
        )

    totals: TokenBenchMetricPayload = {
        "psnr": {"sum": 0.0, "count": 0},
        "ssim": {"sum": 0.0, "count": 0},
    }
    if compute_lpips:
        totals["lpips"] = {"sum": 0.0, "count": 0}
    for original_video, reconstructed_video in zip(original_videos, reconstructed_videos):
        video_metrics = summarize_tokenbench_video_metrics(
            original_video=original_video,
            reconstructed_video=reconstructed_video,
            device=device,
            compute_lpips=compute_lpips,
        )
        for metric_name, metric_value in video_metrics.items():
            totals[metric_name]["sum"] += float(metric_value["sum"])
            totals[metric_name]["count"] += int(metric_value["count"])
    return totals


def merge_metric_payloads(
    current_metrics: TokenBenchMetricPayload,
    update_metrics: TokenBenchMetricPayload,
) -> TokenBenchMetricPayload:
    """Merge two ``{sum, count}`` TokenBench payload dictionaries."""
    merged_metrics: TokenBenchMetricPayload = {}
    for metric_name in set(current_metrics) | set(update_metrics):
        current_value = current_metrics.get(metric_name, {"sum": 0.0, "count": 0})
        update_value = update_metrics.get(metric_name, {"sum": 0.0, "count": 0})
        merged_metrics[metric_name] = {
            "sum": float(current_value["sum"]) + float(update_value["sum"]),
            "count": int(current_value["count"]) + int(update_value["count"]),
        }
    return merged_metrics


def compute_tokenbench_frame_psnr_trace(
    original_video: torch.Tensor,
    reconstructed_video: torch.Tensor,
) -> list[float]:
    """Compute one TokenBench-style PSNR value per frame for diagnostics."""
    original_uint8 = quantize_tokenbench_video(original_video)  # [T,C,H,W]
    reconstructed_uint8 = quantize_tokenbench_video(reconstructed_video)  # [T,C,H,W]
    if original_uint8.shape != reconstructed_uint8.shape:
        raise ValueError(
            f"Expected matching TokenBench video shapes, got {tuple(original_uint8.shape)} and {tuple(reconstructed_uint8.shape)}"
        )
    return [
        compute_tokenbench_clip_psnr(
            original_uint8[frame_idx],  # [C,H,W]
            reconstructed_uint8[frame_idx],  # [C,H,W]
        )
        for frame_idx in range(original_uint8.shape[0])
    ]


def aggregate_framewise_psnr_traces(traces: list[list[float]]) -> list[float]:
    """Compute element-wise mean PSNR across per-video frame traces.

    Truncates all traces to the shortest trace length before averaging, so the
    mean curve length equals the minimum video frame count in the input set.
    This is the standard aggregation for reporting temporal PSNR consistency.

    Args:
        traces: Per-video frame PSNR lists, one list per video. Lengths may vary.

    Returns:
        Mean PSNR at each frame position (length = min trace length), or empty
        list when ``traces`` is empty.
    """
    if not traces:
        return []
    min_len = min(len(t) for t in traces)
    if min_len == 0:
        return []
    n = len(traces)
    return [sum(t[i] for t in traces) / n for i in range(min_len)]


__all__ = [
    "TokenBenchMetricPayload",
    "TokenBenchMetricSummary",
    "TokenBenchVideoMetrics",
    "aggregate_framewise_psnr_traces",
    "compute_tokenbench_clip_psnr",
    "compute_tokenbench_frame_lpips_trace",
    "compute_tokenbench_frame_psnr_trace",
    "compute_tokenbench_video_metrics",
    "compute_tokenbench_video_ssim",
    "get_tokenbench_lpips_model",
    "is_tokenbench_task",
    "merge_metric_payloads",
    "quantize_tokenbench_video",
    "restore_tokenbench_batch_shapes",
    "restore_tokenbench_video_shape",
    "summarize_tokenbench_batch_metrics",
    "summarize_tokenbench_video_metrics",
]

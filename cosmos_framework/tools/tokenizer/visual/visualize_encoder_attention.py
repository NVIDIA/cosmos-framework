#!/usr/bin/env python3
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

"""Visualize UniAE encoder attention artifacts for one image.

Current scope is intentionally narrow:
    - one input image
    - one checkpoint/config pair
    - pooling probe -> patch attention
    - optional encoder patch self-attention export
    - optional encoder self-attention rollout rendering from saved artifacts
    - compact review PNG/JSON artifacts only

This script is the CLI scaffolding layer for attention visualization. The
headline patch self-attention rollout views are built from saved fp32 debug-path
artifacts after the probe path and self-attention export are validated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path("/tmp") / f"matplotlib-{os.getuid()}")

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger as logging
from matplotlib import colormaps as mpl_colormaps
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms import functional as TF

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../../../.."))

from cosmos_framework.checkpoint.uniae.checkpoint_io import load_torch_checkpoint
from cosmos_framework.runtime.io.tokenizer.uniae_paths import configure_hf_cache_env

if hasattr(Image, "Resampling"):
    _BICUBIC = Image.Resampling.BICUBIC
else:
    _BICUBIC = Image.BICUBIC

_DEFAULT_HEATMAP_COLORMAP = "viridis"
_DEFAULT_HEATMAP_SCALING = "linear"
_LOG_HEATMAP_GAIN = 999.0
_PAPER_STYLE_OUTLIER_TOP_FRACTION = 0.02
_EXACT_SPARSE_MIN_RESOLUTION = (64, 64)
_EXACT_SPARSE_MAX_RESOLUTION = (512, 512)
_EXACT_SPARSE_SIZE_FACTOR = 16
_OVERLAY_BASE_DESATURATION = 0.75
_OVERLAY_BASE_DIM = 0.8
_OVERLAY_ALPHA_GAMMA = 0.75
_OVERLAY_CONTOUR_THRESHOLD = 0.6


@dataclass(frozen=True)
class ImageResizeCropMetadata:
    """Geometry used to map attention from model space back to the source image."""

    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    crop_left: int
    crop_top: int
    crop_width: int
    crop_height: int
    resize_scale: float
    resize_scale_y: float | None = None
    resize_scale_x: float | None = None
    original_projection_mode: str = "resample"


@dataclass(frozen=True)
class AttentionQuerySelection:
    """Resolved query token selection for rollout visualizations."""

    mode: str
    input_y: int
    input_x: int
    patch_y: int
    patch_x: int
    token_index: int


@dataclass(frozen=True)
class PromptEmbeddingSpec:
    """One prompt plus its normalized text embedding."""

    mode: str
    label: str
    display_label: str
    artifact_slug: str
    embedding: torch.Tensor
    template_count: int


@dataclass(frozen=True)
class PatchTextAlignmentResult:
    """Prompt-conditioned patch-text cosine on final encoder patch features."""

    spec: PromptEmbeddingSpec
    patch_cosine_similarity: torch.Tensor
    positive_patch_similarity: torch.Tensor
    top_positive_patch_coordinates: list[dict[str, object]]


@dataclass(frozen=True)
class ReconstructionSensitivityResult:
    """Per-patch reconstruction sensitivity derived from deterministic decode occlusion."""

    patch_sensitivity: torch.Tensor
    baseline_error_mean: float
    top_positive_patch_coordinates: list[dict[str, object]]


def setup_environment(user: str | None = None) -> None:
    """Configure shared cache locations for tokenizer tooling."""
    configure_hf_cache_env(user)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for attention visualization."""
    parser = argparse.ArgumentParser(description="Visualize UniAE encoder attention artifacts for one image")
    parser.add_argument("--config", type=str, required=True, help="Experiment config path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (local or s3://)")
    parser.add_argument("--image", type=str, required=True, help="Path to one RGB image")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for PNG/PT/JSON outputs")
    parser.add_argument("--overlay_alpha", type=float, default=0.65, help="Maximum overlay alpha in [0, 1]")
    parser.add_argument(
        "--heatmap_scaling",
        type=str,
        default=_DEFAULT_HEATMAP_SCALING,
        choices=["linear", "log"],
        help="Visualization-only scaling for raw heatmaps and overlays. 'log' makes weak attention more visible.",
    )
    parser.add_argument(
        "--probe_threshold",
        type=float,
        default=None,
        help="Optional mass threshold in (0,1] for DINO-style per-head probe masks.",
    )
    parser.add_argument("--precision", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--use_ema", action="store_true", help="Use EMA weights when available")
    parser.add_argument("--user", type=str, default=None)
    parser.add_argument("--s3_credential", type=str, default=None)
    parser.add_argument("--export_self_attn", action="store_true", help="Export encoder self-attention Q/K/V artifacts")
    parser.add_argument(
        "--self_attn_store_attn",
        action="store_true",
        help="Save full self-attention tensors per layer in addition to Q/K/V.",
    )
    parser.add_argument(
        "--i4_attn_backends",
        type=str,
        default=None,
        help="Optional comma-separated allow/ban filter for COSMOS_ATTN_BACKENDS.",
    )
    parser.add_argument(
        "--sparse_backend",
        type=str,
        default=None,
        choices=["pytorch", "spconv", "torchsparse"],
        help="Optional SPARSE_BACKEND override for reproducible runs.",
    )
    parser.add_argument(
        "--render_rollout",
        action="store_true",
        help="Render encoder self-attention rollout from saved attention artifacts.",
    )
    parser.add_argument(
        "--query_patch",
        "--rollout_query_patch",
        dest="query_patch",
        type=int,
        nargs=2,
        metavar=("Y", "X"),
        default=None,
        help="Optional query patch coordinate in [row,col] patch-grid space for rollout query overlays.",
    )
    parser.add_argument(
        "--query_pixel",
        type=int,
        nargs=2,
        metavar=("Y", "X"),
        default=None,
        help="Optional query pixel coordinate in original-image space for rollout query overlays.",
    )
    parser.add_argument(
        "--prompt_class",
        action="append",
        default=None,
        help=(
            "Optional class-like semantic label to visualize with ImageNet-style template averaging. "
            "Repeat the flag to render multiple patch-text alignment panels."
        ),
    )
    parser.add_argument(
        "--prompt_text",
        action="append",
        default=None,
        help="Optional raw text prompt to visualize. Repeat the flag to render multiple patch-text alignment panels.",
    )
    parser.add_argument(
        "--patch_text_alignment_absolute_threshold",
        type=float,
        default=None,
        help="Optional absolute cosine threshold for patch-text alignment maps. Values below threshold are zeroed.",
    )
    parser.add_argument(
        "--render_teacher_prompt_baseline",
        action="store_true",
        help=(
            "Render SigLIP2 patch-text alignment maps from the frozen internal teacher encoder on the exact same "
            "input for trained-vs-SigLIP2 comparison."
        ),
    )
    return parser.parse_args()


def snapshot_backend_environment() -> dict[str, str | None]:
    """Capture the attention-backend environment so it can be restored."""
    return {
        "COSMOS_ATTN_BACKENDS": os.environ.get("COSMOS_ATTN_BACKENDS"),
        "SPARSE_BACKEND": os.environ.get("SPARSE_BACKEND"),
    }


def apply_backend_environment_overrides(
    i4_attn_backends: str | None, sparse_backend: str | None
) -> dict[str, str | None]:
    """Apply optional backend env overrides and return the previous values."""
    previous_environment = snapshot_backend_environment()
    if i4_attn_backends is not None:
        os.environ["COSMOS_ATTN_BACKENDS"] = i4_attn_backends
    if sparse_backend is not None:
        os.environ["SPARSE_BACKEND"] = sparse_backend
    return previous_environment


def restore_backend_environment(previous_environment: dict[str, str | None]) -> None:
    """Restore a previously captured backend-env snapshot."""
    for key, value in previous_environment.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def resolve_device(device_name: str) -> torch.device:
    """Resolve one user-facing device choice into a torch.device."""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available in this environment.")
    return device


def resolve_effective_precision(requested_precision: str, device: torch.device) -> str:
    """Choose a runtime precision that is safe for the current device."""
    if device.type == "cpu" and requested_precision != "float32":
        logging.warning("CPU probe-attention visualization forces float32 precision for compatibility.")
        return "float32"
    return requested_precision


def prepare_image_for_visualization(
    image: Image.Image,
    *,
    patch_size: tuple[int, int, int],
) -> tuple[
    torch.Tensor, Image.Image, Image.Image, ImageResizeCropMetadata
]:  # returns ([1,T,H,W,C], original RGB, model-view RGB, metadata)
    """Prepare one image with the tokenizer's exact sparse eval preprocessing."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _prepare_dense_media

    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    original_width, original_height = rgb_image.size
    if original_width <= 0 or original_height <= 0:
        raise ValueError(f"Expected positive image dimensions, got {(original_width, original_height)}")

    patch_time, patch_height, patch_width = patch_size
    if patch_height != patch_width:
        raise ValueError(f"Expected square spatial patch size, got {patch_size}.")

    image_tensor = torch.from_numpy(np.array(rgb_image))  # [H,W,3]
    dense_media = _prepare_dense_media(
        image=image_tensor,  # [H,W,3]
        patch_size=patch_size,
        min_resolution=_EXACT_SPARSE_MIN_RESOLUTION,
        max_resolution=_EXACT_SPARSE_MAX_RESOLUTION,
        square_image_length=None,
        size_factor=_EXACT_SPARSE_SIZE_FACTOR,
        random_crop=False,
        padding_type="zero",
        temporal_padding_to=patch_time,
        random_resolution=False,
    )  # [T,Hm,Wm,3]
    model_input = dense_media.unsqueeze(0)  # [1,T,Hm,Wm,3]

    final_height = int(dense_media.shape[1])
    final_width = int(dense_media.shape[2])
    current_height = original_height
    current_width = original_width

    if current_height < _EXACT_SPARSE_MIN_RESOLUTION[0] or current_width < _EXACT_SPARSE_MIN_RESOLUTION[1]:
        height_scale = _EXACT_SPARSE_MIN_RESOLUTION[0] / current_height
        width_scale = _EXACT_SPARSE_MIN_RESOLUTION[1] / current_width
        resize_scale = max(height_scale, width_scale)
        resized_height = round(current_height * resize_scale)
        resized_width = round(current_width * resize_scale)
    elif current_height > _EXACT_SPARSE_MAX_RESOLUTION[0] or current_width > _EXACT_SPARSE_MAX_RESOLUTION[1]:
        height_scale = _EXACT_SPARSE_MAX_RESOLUTION[0] / current_height
        width_scale = _EXACT_SPARSE_MAX_RESOLUTION[1] / current_width
        if (
            round(current_height * min(height_scale, width_scale)) > _EXACT_SPARSE_MIN_RESOLUTION[0]
            and round(current_width * min(height_scale, width_scale)) > _EXACT_SPARSE_MIN_RESOLUTION[1]
        ):
            resize_scale = min(height_scale, width_scale)
        else:
            resize_scale = max(height_scale, width_scale)
        resized_height = round(current_height * resize_scale)
        resized_width = round(current_width * resize_scale)
    else:
        resize_scale = 1.0
        resized_height = current_height
        resized_width = current_width

    target_height = min(max(resized_height, _EXACT_SPARSE_MIN_RESOLUTION[0]), _EXACT_SPARSE_MAX_RESOLUTION[0])
    target_width = min(max(resized_width, _EXACT_SPARSE_MIN_RESOLUTION[1]), _EXACT_SPARSE_MAX_RESOLUTION[1])
    target_height = max(
        target_height // _EXACT_SPARSE_SIZE_FACTOR * _EXACT_SPARSE_SIZE_FACTOR, _EXACT_SPARSE_SIZE_FACTOR
    )
    target_width = max(target_width // _EXACT_SPARSE_SIZE_FACTOR * _EXACT_SPARSE_SIZE_FACTOR, _EXACT_SPARSE_SIZE_FACTOR)
    padded_height = max(resized_height, target_height)
    padded_width = max(resized_width, target_width)
    crop_top = max(0, (padded_height - target_height) // 2)
    crop_left = max(0, (padded_width - target_width) // 2)

    model_view_image = model_range_tensor_to_pil_image(dense_media[0].permute(2, 0, 1))  # [3,Hm,Wm]
    resize_scale_y = float(resized_height) / float(original_height)
    resize_scale_x = float(resized_width) / float(original_width)
    metadata = ImageResizeCropMetadata(
        original_width=original_width,
        original_height=original_height,
        resized_width=padded_width,
        resized_height=padded_height,
        crop_left=crop_left,
        crop_top=crop_top,
        crop_width=final_width,
        crop_height=final_height,
        resize_scale=(resize_scale_y + resize_scale_x) / 2.0,
        resize_scale_y=resize_scale_y,
        resize_scale_x=resize_scale_x,
        original_projection_mode="resample",
    )
    return model_input, rgb_image, model_view_image, metadata


def extract_probe_attention_heads(payload: dict[str, object]) -> torch.Tensor:
    """Return one `[H, N]` probe-attention tensor with one row per head."""
    attn_chunks = payload.get("attn")
    if not isinstance(attn_chunks, list) or len(attn_chunks) != 1:
        raise ValueError("Probe-attention visualization expects exactly one attention chunk in payload['attn'].")
    if not isinstance(attn_chunks[0], torch.Tensor):
        raise TypeError("Probe-attention payload['attn'][0] must be a tensor.")

    attn_chunk = attn_chunks[0].detach().cpu().to(torch.float32)  # [1,H,N]
    if attn_chunk.ndim != 3 or attn_chunk.shape[0] != 1:
        raise ValueError(f"Expected probe attention with shape [1,H,N], got {tuple(attn_chunk.shape)}")
    per_head_attention = attn_chunk.squeeze(0)  # [H,N]
    return per_head_attention


def summarize_top_patch_coordinates(
    coords: torch.Tensor,
    patch_values: torch.Tensor,
    *,
    top_k: int = 8,
) -> list[dict[str, object]]:
    """Return top-k patch coordinates for one `[N]` patch-valued vector."""
    coords_cpu = coords.detach().cpu().to(torch.int64)  # [N,4]
    values_cpu = patch_values.detach().cpu().to(torch.float32)  # [N]
    if coords_cpu.ndim != 2 or coords_cpu.shape[1] != 4:
        raise ValueError(f"Expected coords with shape [N,4], got {tuple(coords_cpu.shape)}.")
    if values_cpu.ndim != 1 or values_cpu.shape[0] != coords_cpu.shape[0]:
        raise ValueError(
            f"Expected one patch value per coord, got {tuple(values_cpu.shape)} for {tuple(coords_cpu.shape)}."
        )
    if values_cpu.numel() == 0 or top_k <= 0:
        return []
    if float(values_cpu.max().item()) <= 0.0:
        return []

    top_values, top_indices = torch.topk(values_cpu, k=min(top_k, int(values_cpu.numel())))  # [K], [K]
    summaries: list[dict[str, object]] = []
    for rank, (token_index_tensor, patch_value_tensor) in enumerate(zip(top_indices, top_values, strict=True), start=1):
        token_index = int(token_index_tensor.item())
        summaries.append(
            {
                "rank": rank,
                "token_index": token_index,
                "patch_y": int(coords_cpu[token_index, 1].item()),
                "patch_x": int(coords_cpu[token_index, 2].item()),
                "value": float(patch_value_tensor.item()),
            }
        )
    return summaries


def summarize_probe_attention_heads(coords: torch.Tensor, per_head_attention: torch.Tensor) -> list[dict[str, object]]:
    """Summarize entropy, border mass, and top patches for each pooling-readout head."""
    coords_cpu = coords.detach().cpu().to(torch.int64)  # [N,4]
    attention_cpu = per_head_attention.detach().cpu().to(torch.float32)  # [H,N]
    if attention_cpu.ndim != 2:
        raise ValueError(f"Expected per_head_attention with shape [H,N], got {tuple(attention_cpu.shape)}.")

    x_coords = coords_cpu[:, 2]  # [N]
    y_coords = coords_cpu[:, 1]  # [N]
    max_x = int(x_coords.max().item()) if x_coords.numel() > 0 else 0
    max_y = int(y_coords.max().item()) if y_coords.numel() > 0 else 0
    border_mask = (x_coords == 0) | (x_coords == max_x) | (y_coords == 0) | (y_coords == max_y)  # [N]
    left_edge_mask = x_coords == 0  # [N]
    safe_attention = attention_cpu.clamp_min(torch.finfo(torch.float32).tiny)  # [H,N]
    entropy = -(attention_cpu * safe_attention.log()).sum(dim=-1)  # [H]
    normalized_entropy = entropy / math.log(float(attention_cpu.shape[-1]))  # [H]
    max_attention, _ = attention_cpu.max(dim=-1)  # [H]
    border_mass = attention_cpu[:, border_mask].sum(dim=-1)  # [H]
    left_edge_mass = attention_cpu[:, left_edge_mask].sum(dim=-1)  # [H]

    summaries: list[dict[str, object]] = []
    for head_idx in range(int(attention_cpu.shape[0])):
        summaries.append(
            {
                "head_index": head_idx,
                "entropy": float(entropy[head_idx].item()),
                "normalized_entropy": float(normalized_entropy[head_idx].item()),
                "max_attention": float(max_attention[head_idx].item()),
                "border_mass": float(border_mass[head_idx].item()),
                "left_edge_mass": float(left_edge_mass[head_idx].item()),
                "top_patches": summarize_top_patch_coordinates(coords_cpu, attention_cpu[head_idx], top_k=8),
            }
        )
    return summaries


def compute_patch_token_norms(patch_features: torch.Tensor) -> torch.Tensor:
    """Compute one L2 norm per patch token from one `[N,C]` feature tensor."""
    features_cpu = patch_features.detach().cpu().to(torch.float32)  # [N,C]
    if features_cpu.ndim != 2:
        raise ValueError(f"Expected patch_features with shape [N,C], got {tuple(features_cpu.shape)}.")
    return features_cpu.norm(dim=-1)  # [N]


def select_top_fraction_outliers(
    patch_norms: torch.Tensor,
    *,
    top_fraction: float = _PAPER_STYLE_OUTLIER_TOP_FRACTION,
) -> tuple[torch.Tensor, float]:
    """Select one exact top-fraction mask for a `[N]` patch-norm vector."""
    if not 0.0 < top_fraction <= 1.0:
        raise ValueError(f"top_fraction must be in (0,1], got {top_fraction}.")
    norms_cpu = patch_norms.detach().cpu().to(torch.float32)  # [N]
    if norms_cpu.ndim != 1:
        raise ValueError(f"Expected patch_norms with shape [N], got {tuple(norms_cpu.shape)}.")
    if norms_cpu.numel() == 0:
        return norms_cpu, 0.0  # [N], scalar

    num_outliers = max(1, int(math.ceil(float(norms_cpu.numel()) * float(top_fraction))))  # scalar
    top_values, top_indices = torch.topk(norms_cpu, k=num_outliers)  # [K], [K]
    outlier_mask = torch.zeros_like(norms_cpu)  # [N]
    outlier_mask[top_indices] = 1.0  # [N]
    threshold_value = float(top_values.min().item())  # scalar
    return outlier_mask, threshold_value


def summarize_patch_norm_distribution(patch_norms: torch.Tensor) -> dict[str, float | int]:
    """Summarize one final-layer patch-norm distribution for metadata."""
    norms_cpu = patch_norms.detach().cpu().to(torch.float32)  # [N]
    if norms_cpu.ndim != 1:
        raise ValueError(f"Expected patch_norms with shape [N], got {tuple(norms_cpu.shape)}.")
    return {
        "num_tokens": int(norms_cpu.numel()),
        "min": float(norms_cpu.min().item()) if norms_cpu.numel() > 0 else 0.0,
        "max": float(norms_cpu.max().item()) if norms_cpu.numel() > 0 else 0.0,
        "mean": float(norms_cpu.mean().item()) if norms_cpu.numel() > 0 else 0.0,
        "median": float(norms_cpu.median().item()) if norms_cpu.numel() > 0 else 0.0,
        "std": float(norms_cpu.std(unbiased=False).item()) if norms_cpu.numel() > 0 else 0.0,
        "p95": float(torch.quantile(norms_cpu, 0.95).item()) if norms_cpu.numel() > 0 else 0.0,
        "p98": float(torch.quantile(norms_cpu, 0.98).item()) if norms_cpu.numel() > 0 else 0.0,
        "p99": float(torch.quantile(norms_cpu, 0.99).item()) if norms_cpu.numel() > 0 else 0.0,
    }


def summarize_layerwise_patch_norms(layer_outputs: list[torch.Tensor]) -> list[dict[str, float | int]]:
    """Summarize per-layer patch-token norms from one execution trace."""
    summaries: list[dict[str, float | int]] = []
    for layer_idx, layer_output in enumerate(layer_outputs):
        layer_norms = compute_patch_token_norms(layer_output)  # [N]
        summaries.append(
            {
                "layer_idx": layer_idx,
                "mean": float(layer_norms.mean().item()),
                "median": float(layer_norms.median().item()),
                "max": float(layer_norms.max().item()),
                "p95": float(torch.quantile(layer_norms, 0.95).item()),
                "p98": float(torch.quantile(layer_norms, 0.98).item()),
            }
        )
    return summaries


def save_patch_norm_histogram(
    output_dir: Path,
    patch_norms: torch.Tensor,
    *,
    threshold_value: float,
    output_name: str,
) -> str:
    """Save one final-layer patch-norm histogram with the outlier threshold marked."""
    norms_cpu = patch_norms.detach().cpu().to(torch.float32)  # [N]
    num_bins = max(10, min(50, int(math.ceil(math.sqrt(float(max(1, norms_cpu.numel())))))))  # scalar
    figure, axis = plt.subplots(figsize=(5.5, 3.5))
    try:
        axis.hist(norms_cpu.numpy(), bins=num_bins, color="#4C72B0", alpha=0.85)
        axis.axvline(threshold_value, color="#DD8452", linestyle="--", linewidth=1.5)
        axis.set_xlabel("Final patch-token L2 norm")
        axis.set_ylabel("Count")
        axis.set_title("Final patch-token norm histogram")
        axis.grid(alpha=0.2, linewidth=0.5)
        figure.tight_layout()
        figure.savefig(output_dir / output_name, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return output_name


def save_layerwise_patch_norm_plot(
    output_dir: Path,
    layer_summaries: list[dict[str, float | int]],
    *,
    output_name: str,
) -> str:
    """Save one line plot summarizing patch-token norm growth across encoder layers."""
    layer_indices = [int(summary["layer_idx"]) for summary in layer_summaries]
    mean_values = [float(summary["mean"]) for summary in layer_summaries]
    median_values = [float(summary["median"]) for summary in layer_summaries]
    p95_values = [float(summary["p95"]) for summary in layer_summaries]
    p98_values = [float(summary["p98"]) for summary in layer_summaries]
    max_values = [float(summary["max"]) for summary in layer_summaries]

    figure, axis = plt.subplots(figsize=(6.0, 3.5))
    try:
        axis.plot(layer_indices, mean_values, label="mean", linewidth=1.5)
        axis.plot(layer_indices, median_values, label="median", linewidth=1.5)
        axis.plot(layer_indices, p95_values, label="p95", linewidth=1.5)
        axis.plot(layer_indices, p98_values, label="p98", linewidth=1.5)
        axis.plot(layer_indices, max_values, label="max", linewidth=1.5)
        axis.set_xlabel("Encoder layer")
        axis.set_ylabel("Patch-token L2 norm")
        axis.set_title("Patch-token norms across encoder depth")
        axis.grid(alpha=0.2, linewidth=0.5)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output_dir / output_name, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return output_name


def render_outlier_token_analysis(
    output_dir: Path,
    *,
    coords: torch.Tensor,
    final_encoder_features: torch.Tensor,
    layer_outputs: list[torch.Tensor],
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
    outlier_top_fraction: float = _PAPER_STYLE_OUTLIER_TOP_FRACTION,
) -> dict[str, object]:
    """Render paper-style high-norm token diagnostics from final encoder patch features."""
    final_patch_norms = compute_patch_token_norms(final_encoder_features)  # [N]
    outlier_mask, threshold_value = select_top_fraction_outliers(
        final_patch_norms,
        top_fraction=outlier_top_fraction,
    )  # [N], scalar
    distribution_summary = summarize_patch_norm_distribution(final_patch_norms)
    layer_summaries = summarize_layerwise_patch_norms(layer_outputs)
    outlier_count = int(outlier_mask.sum().item())  # scalar
    outlier_fraction = float(outlier_mask.mean().item()) if outlier_mask.numel() > 0 else 0.0  # scalar
    top_outlier_coordinates = summarize_top_patch_coordinates(coords, final_patch_norms * outlier_mask, top_k=8)

    _, norm_overlay = render_attention_images(
        coords=coords,
        attention_values=final_patch_norms,
        preprocess=preprocess,
        original_image=original_image,
        overlay_alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
    )
    norm_overlay_path = "final-patch-norm_overlay.png"
    norm_overlay.save(output_dir / norm_overlay_path)
    _, outlier_overlay = render_attention_images(
        coords=coords,
        attention_values=outlier_mask,
        preprocess=preprocess,
        original_image=original_image,
        overlay_alpha=overlay_alpha,
        heatmap_scaling="linear",
        normalization_range=(0.0, 1.0),
    )
    outlier_overlay_path = "final-patch-outlier-mask_overlay.png"
    outlier_overlay.save(output_dir / outlier_overlay_path)
    histogram_name = save_patch_norm_histogram(
        output_dir,
        final_patch_norms,
        threshold_value=threshold_value,
        output_name="final-patch-norm-histogram.png",
    )
    layer_plot_name = save_layerwise_patch_norm_plot(
        output_dir,
        layer_summaries,
        output_name="layerwise-patch-norm-summary.png",
    )

    return {
        "method": (
            "Paper-style outlier-token analysis over the final encoder block output before the encoder's final "
            "post-layernorm. Following Darcet et al., high-norm patches are treated as candidate outlier / "
            "register-like tokens."
        ),
        "feature_source": "last_encoder_block_output_pre_post_layernorm",
        "paper_alignment_note": (
            "The paper reports that roughly 2% of tokens become high-norm outliers. This visualization marks the "
            "top 2% highest-norm final patch tokens per image to inspect whether the same behavior is present."
        ),
        "artifacts": {
            "final_patch_norm_overlay": norm_overlay_path,
            "final_patch_outlier_mask_overlay": outlier_overlay_path,
            "final_patch_norm_histogram": histogram_name,
            "layerwise_patch_norm_summary": layer_plot_name,
        },
        "outlier_threshold": {
            "method": f"top_fraction_{outlier_top_fraction:.4f}_per_image",
            "top_fraction": float(outlier_top_fraction),
            "threshold_value": threshold_value,
            "outlier_count": outlier_count,
            "outlier_fraction": outlier_fraction,
        },
        "final_patch_norm_distribution": distribution_summary,
        "top_outlier_patch_coordinates": top_outlier_coordinates,
        "layerwise_patch_norms": layer_summaries,
    }


def build_patch_attention_grid(coords: torch.Tensor, attention_values: torch.Tensor) -> torch.Tensor:
    """Map one attention value per patch token onto a dense [Y, X] grid."""
    coords_cpu = coords.detach().cpu().to(torch.int64)  # [N,4]
    values_cpu = attention_values.detach().cpu().to(torch.float32)  # [N]
    if coords_cpu.ndim != 2 or coords_cpu.shape[1] != 4:
        raise ValueError(f"Expected coords with shape [N,4], got {tuple(coords_cpu.shape)}")
    if values_cpu.ndim != 1 or values_cpu.shape[0] != coords_cpu.shape[0]:
        raise ValueError(
            f"Expected one attention value per coord, got {tuple(values_cpu.shape)} for {tuple(coords_cpu.shape)}."
        )

    times = coords_cpu[:, 0]  # [N]
    y_coords = coords_cpu[:, 1]  # [N]
    x_coords = coords_cpu[:, 2]  # [N]
    z_coords = coords_cpu[:, 3]  # [N]
    if not bool(torch.all(times == 0).item()):
        raise AssertionError("Image-mode probe attention expects coords[:,0] == 0 for all patch tokens.")
    if not bool(torch.all(z_coords == 0).item()):
        raise AssertionError("Image-mode probe attention expects coords[:,3] == 0 for all patch tokens.")

    x_coords = x_coords - x_coords.min()  # [N]
    y_coords = y_coords - y_coords.min()  # [N]
    grid_width = int(x_coords.max().item()) + 1 if x_coords.numel() > 0 else 0
    grid_height = int(y_coords.max().item()) + 1 if y_coords.numel() > 0 else 0
    linear_indices = y_coords * max(grid_width, 1) + x_coords  # [N]
    if linear_indices.unique().numel() != linear_indices.numel():
        raise AssertionError("Patch coords must be unique when reconstructing a dense attention grid.")
    expected_tokens = grid_height * grid_width
    if values_cpu.numel() != expected_tokens:
        raise AssertionError(
            "Patch attention grid reconstruction expects full dense image coverage, "
            f"got {values_cpu.numel()} tokens for grid {(grid_height, grid_width)}."
        )

    grid = torch.zeros((grid_height, grid_width), dtype=torch.float32)  # [Gh,Gw]
    grid[y_coords, x_coords] = values_cpu  # [Gh,Gw]
    return grid


def get_patch_grid_shape(coords: torch.Tensor) -> tuple[int, int]:
    """Return the dense `[grid_height, grid_width]` implied by image-mode coords."""
    coords_cpu = coords.detach().cpu().to(torch.int64)  # [N,4]
    if coords_cpu.ndim != 2 or coords_cpu.shape[1] != 4:
        raise ValueError(f"Expected coords with shape [N,4], got {tuple(coords_cpu.shape)}.")

    times = coords_cpu[:, 0]  # [N]
    y_coords = coords_cpu[:, 1]  # [N]
    x_coords = coords_cpu[:, 2]  # [N]
    z_coords = coords_cpu[:, 3]  # [N]
    if not bool(torch.all(times == 0).item()):
        raise AssertionError("Image-mode patch-grid shape expects coords[:,0] == 0 for all patch tokens.")
    if not bool(torch.all(z_coords == 0).item()):
        raise AssertionError("Image-mode patch-grid shape expects coords[:,3] == 0 for all patch tokens.")

    y_coords = y_coords - y_coords.min()  # [N]
    x_coords = x_coords - x_coords.min()  # [N]
    grid_height = int(y_coords.max().item()) + 1 if y_coords.numel() > 0 else 0
    grid_width = int(x_coords.max().item()) + 1 if x_coords.numel() > 0 else 0
    return grid_height, grid_width


def resolve_query_patch_from_original_pixel(
    coords: torch.Tensor,
    metadata: ImageResizeCropMetadata,
    pixel_y: int,
    pixel_x: int,
) -> tuple[int, int]:
    """Map one original-image pixel query into one `(patch_y, patch_x)` token coordinate."""
    if pixel_y < 0 or pixel_y >= metadata.original_height or pixel_x < 0 or pixel_x >= metadata.original_width:
        raise ValueError(
            f"Query pixel (y={pixel_y}, x={pixel_x}) is outside the original image size "
            f"{(metadata.original_height, metadata.original_width)}."
        )

    grid_height, grid_width = get_patch_grid_shape(coords)
    if grid_height <= 0 or grid_width <= 0:
        raise ValueError("Cannot resolve a query pixel without a non-empty patch grid.")

    resize_scale_y = metadata.resize_scale_y if metadata.resize_scale_y is not None else metadata.resize_scale
    resize_scale_x = metadata.resize_scale_x if metadata.resize_scale_x is not None else metadata.resize_scale
    resized_y = min(metadata.resized_height - 1, int(pixel_y * resize_scale_y))  # scalar
    resized_x = min(metadata.resized_width - 1, int(pixel_x * resize_scale_x))  # scalar
    crop_bottom = metadata.crop_top + metadata.crop_height
    crop_right = metadata.crop_left + metadata.crop_width
    if (
        resized_y < metadata.crop_top
        or resized_y >= crop_bottom
        or resized_x < metadata.crop_left
        or resized_x >= crop_right
    ):
        crop_top_original = metadata.crop_top / resize_scale_y
        crop_left_original = metadata.crop_left / resize_scale_x
        crop_bottom_original = crop_bottom / resize_scale_y
        crop_right_original = crop_right / resize_scale_x
        raise ValueError(
            f"Query pixel (y={pixel_y}, x={pixel_x}) falls outside the model crop. "
            f"Approx original crop bounds are y in [{crop_top_original:.1f}, {crop_bottom_original:.1f}) and "
            f"x in [{crop_left_original:.1f}, {crop_right_original:.1f})."
        )

    crop_local_y = resized_y - metadata.crop_top  # scalar
    crop_local_x = resized_x - metadata.crop_left  # scalar
    patch_y = min(grid_height - 1, int(crop_local_y * grid_height / metadata.crop_height))
    patch_x = min(grid_width - 1, int(crop_local_x * grid_width / metadata.crop_width))
    return patch_y, patch_x


def resolve_rollout_query_selection(
    coords: torch.Tensor,
    metadata: ImageResizeCropMetadata,
    query_patch: tuple[int, int] | None,
    query_pixel: tuple[int, int] | None,
) -> AttentionQuerySelection | None:
    """Resolve one optional query specification into a concrete rollout token index."""
    if query_patch is not None and query_pixel is not None:
        raise ValueError("Use only one of --query_patch or --query_pixel for rollout query overlays.")
    if query_patch is None and query_pixel is None:
        return None

    if query_patch is not None:
        patch_y, patch_x = query_patch
        token_index = get_patch_token_index(coords, patch_y=patch_y, patch_x=patch_x)
        return AttentionQuerySelection(
            mode="patch",
            input_y=patch_y,
            input_x=patch_x,
            patch_y=patch_y,
            patch_x=patch_x,
            token_index=token_index,
        )

    assert query_pixel is not None
    pixel_y, pixel_x = query_pixel
    patch_y, patch_x = resolve_query_patch_from_original_pixel(
        coords,
        metadata,
        pixel_y=pixel_y,
        pixel_x=pixel_x,
    )
    token_index = get_patch_token_index(coords, patch_y=patch_y, patch_x=patch_x)
    return AttentionQuerySelection(
        mode="pixel",
        input_y=pixel_y,
        input_x=pixel_x,
        patch_y=patch_y,
        patch_x=patch_x,
        token_index=token_index,
    )


def upsample_attention_grid_nearest(grid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Nearest-neighbor upsample one [Y, X] attention grid to one image resolution."""
    target_height, target_width = size
    if target_height <= 0 or target_width <= 0:
        raise ValueError(f"Expected positive output size, got {size}")
    grid_tensor = grid.detach().cpu().to(torch.float32)  # [Gh,Gw]
    upsampled = (
        F.interpolate(
            grid_tensor.unsqueeze(0).unsqueeze(0),
            size=(target_height, target_width),
            mode="nearest-exact",
        )
        .squeeze(0)
        .squeeze(0)
    )  # [H,W]
    return upsampled


def project_attention_crop_to_original_resolution(
    grid: torch.Tensor,
    metadata: ImageResizeCropMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:  # returns ([Hc,Wc], [Ho,Wo])
    """Project one crop-local patch grid back to the original image geometry."""
    crop_heatmap = upsample_attention_grid_nearest(grid, (metadata.crop_height, metadata.crop_width))  # [Hc,Wc]
    resized_canvas = torch.zeros((metadata.resized_height, metadata.resized_width), dtype=torch.float32)  # [Hr,Wr]
    resized_canvas[
        metadata.crop_top : metadata.crop_top + metadata.crop_height,
        metadata.crop_left : metadata.crop_left + metadata.crop_width,
    ] = crop_heatmap  # [Hr,Wr]
    if metadata.original_projection_mode == "crop":
        original_canvas = resized_canvas[: metadata.original_height, : metadata.original_width].clone()  # [Ho,Wo]
    else:
        original_canvas = (
            F.interpolate(
                resized_canvas.unsqueeze(0).unsqueeze(0),
                size=(metadata.original_height, metadata.original_width),
                mode="nearest-exact",
            )
            .squeeze(0)
            .squeeze(0)
        )  # [Ho,Wo]
    return crop_heatmap, original_canvas


def normalize_attention_map(
    heatmap: torch.Tensor,
    scaling: str = _DEFAULT_HEATMAP_SCALING,
    value_range: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Normalize one attention map into [0, 1] for visualization."""
    heatmap_tensor = heatmap.detach().cpu().to(torch.float32)  # [H,W]
    if heatmap_tensor.numel() == 0:
        return heatmap_tensor
    if value_range is None:
        min_value = float(heatmap_tensor.min().item())
        max_value = float(heatmap_tensor.max().item())
    else:
        min_value, max_value = value_range
    if max_value <= min_value:
        if max_value > 0.0:
            return torch.ones_like(heatmap_tensor)  # [H,W]
        return torch.zeros_like(heatmap_tensor)  # [H,W]
    normalized = (heatmap_tensor - min_value) / (max_value - min_value)  # [H,W]
    if scaling == "linear":
        return normalized
    if scaling == "log":
        normalized = torch.log1p(normalized * _LOG_HEATMAP_GAIN) / math.log1p(_LOG_HEATMAP_GAIN)  # [H,W]
        return normalized
    raise ValueError(f"Unsupported heatmap scaling '{scaling}'.")


def attention_heat_rgb(normalized_heatmap: torch.Tensor) -> torch.Tensor:
    """Convert one normalized attention map into one Matplotlib RGB heat palette."""
    clamped = normalized_heatmap.clamp(0.0, 1.0)  # [H,W]
    heat_rgba = mpl_colormaps[_DEFAULT_HEATMAP_COLORMAP](clamped.numpy())  # [H,W,4]
    heat_rgb = torch.from_numpy(heat_rgba[..., :3]).permute(2, 0, 1).to(torch.float32)  # [3,H,W]
    return heat_rgb


def render_attention_heatmap(
    heatmap: torch.Tensor,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
    normalization_range: tuple[float, float] | None = None,
) -> Image.Image:
    """Render one standalone heatmap image."""
    normalized = normalize_attention_map(heatmap, scaling=heatmap_scaling, value_range=normalization_range)  # [H,W]
    heat_rgb = attention_heat_rgb(normalized)  # [3,H,W]
    return TF.to_pil_image(heat_rgb.clamp(0.0, 1.0))


def render_attention_overlay(
    image: Image.Image,
    heatmap: torch.Tensor,
    alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
    normalization_range: tuple[float, float] | None = None,
) -> Image.Image:
    """Blend one attention map onto the original RGB image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"overlay alpha must be in [0, 1], got {alpha}")

    base_image = TF.pil_to_tensor(image.convert("RGB")).to(torch.float32) / 255.0  # [3,H,W]
    normalized = normalize_attention_map(heatmap, scaling=heatmap_scaling, value_range=normalization_range)  # [H,W]
    heat_rgb = attention_heat_rgb(normalized)  # [3,H,W]
    grayscale = (0.299 * base_image[0:1] + 0.587 * base_image[1:2] + 0.114 * base_image[2:3]).expand_as(
        base_image
    )  # [3,H,W]
    spotlight_base = (
        base_image * (1.0 - _OVERLAY_BASE_DESATURATION) + grayscale * _OVERLAY_BASE_DESATURATION
    ) * _OVERLAY_BASE_DIM  # [3,H,W]
    alpha_map = normalized.clamp(0.0, 1.0).pow(_OVERLAY_ALPHA_GAMMA).unsqueeze(0) * float(alpha)  # [1,H,W]
    blended = spotlight_base * (1.0 - alpha_map) + heat_rgb * alpha_map  # [3,H,W]

    contour_mask = (normalized >= _OVERLAY_CONTOUR_THRESHOLD).to(torch.float32)  # [H,W]
    if bool(contour_mask.any().item()):
        contour_batch = contour_mask.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        dilated = F.max_pool2d(contour_batch, kernel_size=3, stride=1, padding=1)  # [1,1,H,W]
        eroded = 1.0 - F.max_pool2d(1.0 - contour_batch, kernel_size=3, stride=1, padding=1)  # [1,1,H,W]
        contour = (dilated - eroded).clamp(0.0, 1.0).squeeze(0)  # [1,H,W]
        blended = blended * (1.0 - contour) + contour  # [3,H,W]
    return TF.to_pil_image(blended.clamp(0.0, 1.0))


def project_crop_map_to_original_resolution(
    crop_map: torch.Tensor,
    metadata: ImageResizeCropMetadata,
) -> torch.Tensor:
    """Project one crop-resolution map back to the original image geometry."""
    crop_map_tensor = crop_map.detach().cpu().to(torch.float32)  # [Hc,Wc]
    expected_crop_shape = (metadata.crop_height, metadata.crop_width)
    if tuple(crop_map_tensor.shape) != expected_crop_shape:
        raise ValueError(f"Expected crop_map with shape {expected_crop_shape}, got {tuple(crop_map_tensor.shape)}.")

    resized_canvas = torch.zeros((metadata.resized_height, metadata.resized_width), dtype=torch.float32)  # [Hr,Wr]
    resized_canvas[
        metadata.crop_top : metadata.crop_top + metadata.crop_height,
        metadata.crop_left : metadata.crop_left + metadata.crop_width,
    ] = crop_map_tensor  # [Hr,Wr]
    if metadata.original_projection_mode == "crop":
        original_canvas = resized_canvas[: metadata.original_height, : metadata.original_width].clone()  # [Ho,Wo]
    else:
        original_canvas = (
            F.interpolate(
                resized_canvas.unsqueeze(0).unsqueeze(0),  # [1,1,Hr,Wr]
                size=(metadata.original_height, metadata.original_width),
                mode="nearest-exact",
            )
            .squeeze(0)
            .squeeze(0)
        )  # [Ho,Wo]
    return original_canvas


def project_crop_rgb_to_original_resolution(
    crop_image: torch.Tensor,
    metadata: ImageResizeCropMetadata,
) -> torch.Tensor:
    """Project one crop-resolution RGB image back to the original image geometry."""
    crop_image_tensor = crop_image.detach().cpu().to(torch.float32)  # [3,Hc,Wc]
    expected_crop_shape = (3, metadata.crop_height, metadata.crop_width)
    if tuple(crop_image_tensor.shape) != expected_crop_shape:
        raise ValueError(f"Expected crop_image with shape {expected_crop_shape}, got {tuple(crop_image_tensor.shape)}.")

    resized_canvas = torch.zeros((3, metadata.resized_height, metadata.resized_width), dtype=torch.float32)  # [3,Hr,Wr]
    resized_canvas[
        :,
        metadata.crop_top : metadata.crop_top + metadata.crop_height,
        metadata.crop_left : metadata.crop_left + metadata.crop_width,
    ] = crop_image_tensor  # [3,Hr,Wr]
    if metadata.original_projection_mode == "crop":
        original_canvas = resized_canvas[:, : metadata.original_height, : metadata.original_width].clone()  # [3,Ho,Wo]
    else:
        original_canvas = F.interpolate(
            resized_canvas.unsqueeze(0),  # [1,3,Hr,Wr]
            size=(metadata.original_height, metadata.original_width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)  # [3,Ho,Wo]
    return original_canvas


def model_range_tensor_to_pil_image(image_tensor: torch.Tensor) -> Image.Image:
    """Convert one `[-1, 1]` RGB tensor into one PIL image."""
    if image_tensor.ndim != 3 or image_tensor.shape[0] != 3:
        raise ValueError(f"Expected image tensor with shape [3,H,W], got {tuple(image_tensor.shape)}.")
    image_rgb = ((image_tensor.detach().cpu().to(torch.float32).clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(
        0.0, 1.0
    )  # [3,H,W]
    return TF.to_pil_image(image_rgb)


def compute_reconstruction_error_map(
    input_image: torch.Tensor,
    reconstruction_image: torch.Tensor,
) -> torch.Tensor:
    """Compute one per-pixel mean absolute reconstruction error map in `[0, 1]` RGB space."""
    if input_image.shape != reconstruction_image.shape:
        raise ValueError(
            f"Expected matching image shapes for reconstruction error, got {tuple(input_image.shape)} and "
            f"{tuple(reconstruction_image.shape)}."
        )
    input_rgb = ((input_image.detach().cpu().to(torch.float32).clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(0.0, 1.0)  # [3,H,W]
    reconstruction_rgb = ((reconstruction_image.detach().cpu().to(torch.float32).clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(
        0.0, 1.0
    )  # [3,H,W]
    error_map = (reconstruction_rgb - input_rgb).abs().mean(dim=0)  # [H,W]
    return error_map


@torch.inference_mode()
def decode_reconstruction_from_encoder_hidden(
    model: Any,
    encoder_hidden: Any,
    *,
    target_hw: tuple[int, int] | None = None,
) -> torch.Tensor:  # returns [3,H,W]
    """Project one final encoder state into one deterministic reconstruction image."""
    from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
        DiagonalGaussianDistribution,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import sparse_to_img_list

    posterior_stats = model.network.proj(encoder_hidden)  # sparse tensor moments
    posterior = DiagonalGaussianDistribution(posterior_stats, deterministic=True)
    latent = posterior_stats.replace(posterior.mode())  # sparse latent tensor
    reconstruction_sparse = model.network.decode(latent, training=False).sample  # sparse decoded RGB

    patch_size = tuple(getattr(model.network, "patch_size", (1, 16, 16)))
    reconstruction_list = sparse_to_img_list(
        reconstruction_sparse, patch_size, task_type="image_rec"
    )  # list[[T,3,H,W]]
    if len(reconstruction_list) != 1:
        raise ValueError(f"Expected exactly one reconstructed image, got {len(reconstruction_list)}.")

    reconstruction_tensor = reconstruction_list[0]  # [T,3,H,W]
    if reconstruction_tensor.ndim != 4:
        raise ValueError(
            f"Expected reconstruction tensor with shape [T,3,H,W], got {tuple(reconstruction_tensor.shape)}."
        )

    reconstruction_image = reconstruction_tensor[0].detach().cpu()  # [3,H,W]
    if target_hw is not None:
        target_height, target_width = target_hw
        reconstruction_image = reconstruction_image[:, :target_height, :target_width]  # [3,H,W]
    return reconstruction_image


@torch.inference_mode()
def reconstruct_image_batch(
    model: Any,
    image_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:  # returns ([3,H,W], [3,H,W])
    """Run one encode/decode pass and return one crop-local input/reconstruction pair."""
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import batch_tensor_to_sparse  # noqa: I001 - preserve source import order
    from cosmos_framework.data.tokenizer.visual.model_batch import crop_tensors_to_match
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import sparse_to_img_list

    if not hasattr(model, "network"):
        raise AttributeError("Expected a tokenizer model with model.network")

    patch_size = tuple(getattr(model.network, "patch_size", (1, 16, 16)))
    sparse_input = batch_tensor_to_sparse(image_batch, patch_size)  # [N,C]
    _, _, encoder_hidden = model.network.encode(  # encoder_hidden: SparseTensor
        sparse_input,
        normalize=False,
        compute_image_feat=False,
    )

    input_list = sparse_to_img_list(sparse_input, patch_size, task_type="image_rec")  # list[[T,3,H,W]]
    target_hw = (int(input_list[0].shape[-2]), int(input_list[0].shape[-1]))
    reconstruction_image = decode_reconstruction_from_encoder_hidden(
        model,
        encoder_hidden,
        target_hw=target_hw,
    )  # [3,H,W]
    reconstruction_list = [reconstruction_image.unsqueeze(0)]  # list[[T,3,H,W]]
    reconstruction_list = crop_tensors_to_match(reconstruction_list, input_list)  # list[[T,3,H,W]]

    if len(input_list) != 1 or len(reconstruction_list) != 1:
        raise ValueError(
            f"Expected exactly one reconstructed image for visualization, got {len(input_list)} inputs and "
            f"{len(reconstruction_list)} reconstructions."
        )

    input_tensor = input_list[0]  # [T,3,H,W]
    reconstruction_tensor = reconstruction_list[0]  # [T,3,H,W]
    if input_tensor.ndim != 4 or reconstruction_tensor.ndim != 4:
        raise ValueError(
            f"Expected image_rec tensors with shape [T,3,H,W], got {tuple(input_tensor.shape)} and "
            f"{tuple(reconstruction_tensor.shape)}."
        )
    return input_tensor[0].detach().cpu(), reconstruction_tensor[0].detach().cpu()  # [3,H,W], [3,H,W]


@torch.inference_mode()
def compute_reconstruction_sensitivity_from_final_features(
    model: Any,
    encoder_hidden: Any,
    *,
    coords: torch.Tensor,
    input_image: torch.Tensor,
    baseline_reconstruction_image: torch.Tensor,
) -> ReconstructionSensitivityResult:
    """Measure reconstruction sensitivity by zero-occluding one final encoder patch at a time."""
    base_error_map = compute_reconstruction_error_map(input_image, baseline_reconstruction_image)  # [H,W]
    base_error_mean = float(base_error_map.mean().item())  # scalar
    base_features = encoder_hidden.feats.detach()  # [N,C]
    num_tokens = int(base_features.shape[0])
    patch_sensitivity = torch.zeros((num_tokens,), dtype=torch.float32)  # [N]
    target_hw = (
        int(baseline_reconstruction_image.shape[-2]),
        int(baseline_reconstruction_image.shape[-1]),
    )
    log_interval = max(1, num_tokens // 8)

    for token_index in range(num_tokens):
        occluded_features = base_features.clone()  # [N,C]
        occluded_features[token_index] = 0  # [N,C]
        occluded_hidden = encoder_hidden.replace(occluded_features)  # sparse tensor
        occluded_reconstruction = decode_reconstruction_from_encoder_hidden(
            model,
            occluded_hidden,
            target_hw=target_hw,
        )  # [3,H,W]
        occluded_error_map = compute_reconstruction_error_map(input_image, occluded_reconstruction)  # [H,W]
        patch_sensitivity[token_index] = max(0.0, float(occluded_error_map.mean().item()) - base_error_mean)  # [N]
        if (token_index + 1) % log_interval == 0 or token_index + 1 == num_tokens:
            logging.info(
                "Reconstruction sensitivity progress: "
                f"{token_index + 1}/{num_tokens} patches ({100.0 * (token_index + 1) / num_tokens:.1f}%)"
            )

    return ReconstructionSensitivityResult(
        patch_sensitivity=patch_sensitivity,  # [N]
        baseline_error_mean=base_error_mean,
        top_positive_patch_coordinates=summarize_top_patch_coordinates(coords, patch_sensitivity, top_k=8),
    )


def render_reconstruction_sensitivity_artifacts(
    output_dir: Path,
    *,
    coords: torch.Tensor,
    sensitivity_result: ReconstructionSensitivityResult,
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
) -> dict[str, object]:
    """Render one original-image-aligned reconstruction sensitivity map."""
    sensitivity_artifacts = render_attention_values(
        output_dir,
        "reconstruction_sensitivity",
        coords=coords,
        attention_values=sensitivity_result.patch_sensitivity,
        preprocess=preprocess,
        original_image=original_image,
        overlay_alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
        heatmap_name_override="reconstruction-sensitivity.png",
        overlay_name_override="reconstruction-sensitivity_overlay.png",
    )
    sensitivity_values = sensitivity_result.patch_sensitivity  # [N]
    return {
        "artifacts": {
            "reconstruction_sensitivity_heatmap": sensitivity_artifacts["heatmap"],
            "reconstruction_sensitivity_overlay": sensitivity_artifacts["overlay"],
        },
        "method": (
            "Per-patch deterministic reconstruction sensitivity. One final encoder patch feature is zero-occluded, "
            "then the real proj -> posterior-mode -> decoder path is rerun and the increase in mean RGB "
            "reconstruction error is measured."
        ),
        "latent_decode_mode": "posterior_mode_deterministic",
        "baseline_error_mean": sensitivity_result.baseline_error_mean,
        "sensitivity_stats": {
            "max": float(sensitivity_values.max().item()) if sensitivity_values.numel() > 0 else 0.0,
            "mean": float(sensitivity_values.mean().item()) if sensitivity_values.numel() > 0 else 0.0,
            "min": float(sensitivity_values.min().item()) if sensitivity_values.numel() > 0 else 0.0,
            "num_positive_patches": int((sensitivity_values > 0).sum().item()),
        },
        "top_positive_patch_coordinates": sensitivity_result.top_positive_patch_coordinates,
        "note": (
            "High sensitivity means zeroing that final encoder patch harms reconstruction fidelity more. "
            "This is a reconstruction-side diagnostic, not a semantic localization map."
        ),
    }


def render_reconstruction_artifacts(
    output_dir: Path,
    *,
    input_image: torch.Tensor,
    reconstruction_image: torch.Tensor,
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
) -> dict[str, object]:
    """Render reconstruction and one original-image-aligned reconstruction-error map."""
    reconstruction_pil = model_range_tensor_to_pil_image(reconstruction_image)
    reconstruction_pil.save(output_dir / "reconstruction.png")
    projected_reconstruction = project_crop_rgb_to_original_resolution(
        ((reconstruction_image.detach().cpu().to(torch.float32).clamp(-1.0, 1.0) + 1.0) / 2.0).clamp(
            0.0, 1.0
        ),  # [3,H,W]
        preprocess,
    )  # [3,Ho,Wo]
    TF.to_pil_image(projected_reconstruction).save(output_dir / "reconstruction_projected.png")

    crop_error_map = compute_reconstruction_error_map(input_image, reconstruction_image)  # [Hc,Wc]
    original_error_map = project_crop_map_to_original_resolution(crop_error_map, preprocess)  # [Ho,Wo]
    error_overlay = render_attention_overlay(
        original_image,
        original_error_map,
        alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
    )
    error_overlay.save(output_dir / "reconstruction_error_overlay.png")

    return {
        "artifacts": {
            "reconstruction": "reconstruction.png",
            "reconstruction_projected": "reconstruction_projected.png",
            "reconstruction_error_overlay": "reconstruction_error_overlay.png",
        },
        "error_metric": "mean_abs_rgb",
        "heatmap_scaling": heatmap_scaling,
        "error_stats": {
            "mean": float(crop_error_map.mean().item()),
            "max": float(crop_error_map.max().item()),
            "min": float(crop_error_map.min().item()),
        },
        "note": (
            "Reconstruction error is computed on the crop-local model view in [0,1] RGB space, then projected back "
            "to the original image geometry with zeros outside the model crop."
        ),
    }


def compute_query_patch_box_in_original_image(
    coords: torch.Tensor,
    token_index: int,
    metadata: ImageResizeCropMetadata,
) -> tuple[int, int, int, int]:
    """Project one query token back to its original-image pixel box."""
    if token_index < 0 or token_index >= int(coords.shape[0]):
        raise ValueError(f"Query token index {token_index} is outside coords with {coords.shape[0]} tokens.")

    marker_values = torch.zeros((coords.shape[0],), dtype=torch.float32)  # [N]
    marker_values[token_index] = 1.0  # [N]
    marker_grid = build_patch_attention_grid(coords, marker_values)  # [Gh,Gw]
    _, original_marker = project_attention_crop_to_original_resolution(marker_grid, metadata)  # [Ho,Wo]
    marker_mask = original_marker > 0.0  # [Ho,Wo]
    marker_locations = marker_mask.nonzero(as_tuple=False)  # [M,2]
    if marker_locations.numel() == 0:
        raise RuntimeError(f"Failed to project query token {token_index} back to original-image space.")

    top = int(marker_locations[:, 0].min().item())
    bottom = int(marker_locations[:, 0].max().item()) + 1
    left = int(marker_locations[:, 1].min().item())
    right = int(marker_locations[:, 1].max().item()) + 1
    return left, top, right, bottom


def draw_query_patch_marker(
    image: Image.Image,
    marker_box_xyxy: tuple[int, int, int, int],
    color: tuple[int, int, int] = (0, 255, 255),
    width: int = 2,
) -> Image.Image:
    """Draw one outline marker for the query patch on an RGB image."""
    marked_image = image.copy()
    draw = ImageDraw.Draw(marked_image)
    left, top, right, bottom = marker_box_xyxy
    for inset in range(width):
        draw.rectangle(
            (
                left + inset,
                top + inset,
                max(left + inset, right - 1 - inset),
                max(top + inset, bottom - 1 - inset),
            ),
            outline=color,
        )
    return marked_image


def render_attention_values(
    output_dir: Path,
    artifact_stem: str,
    *,
    coords: torch.Tensor,
    attention_values: torch.Tensor,
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
    normalization_range: tuple[float, float] | None = None,
    query_marker_box_xyxy: tuple[int, int, int, int] | None = None,
    heatmap_name_override: str | None = None,
    overlay_name_override: str | None = None,
) -> dict[str, str]:
    """Render one `[N]` token-attention vector into heatmap and overlay PNGs."""
    heatmap_image, overlay_image = render_attention_images(
        coords=coords,
        attention_values=attention_values,
        preprocess=preprocess,
        original_image=original_image,
        overlay_alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
        normalization_range=normalization_range,
        query_marker_box_xyxy=query_marker_box_xyxy,
    )

    heatmap_name = heatmap_name_override or f"{artifact_stem}_heatmap.png"
    overlay_name = overlay_name_override or f"{artifact_stem}.png"
    heatmap_image.save(output_dir / heatmap_name)
    overlay_image.save(output_dir / overlay_name)
    return {
        "heatmap": heatmap_name,
        "overlay": overlay_name,
    }


def render_attention_images(
    *,
    coords: torch.Tensor,
    attention_values: torch.Tensor,
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
    normalization_range: tuple[float, float] | None = None,
    query_marker_box_xyxy: tuple[int, int, int, int] | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Render one `[N]` token-attention vector into one heatmap and one overlay image."""
    attention_grid = build_patch_attention_grid(coords, attention_values)  # [Gh,Gw]
    _, original_heatmap = project_attention_crop_to_original_resolution(attention_grid, preprocess)  # [Ho,Wo]
    heatmap_image = render_attention_heatmap(
        original_heatmap,
        heatmap_scaling=heatmap_scaling,
        normalization_range=normalization_range,
    )
    overlay_image = render_attention_overlay(
        original_image,
        original_heatmap,
        alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
        normalization_range=normalization_range,
    )
    if query_marker_box_xyxy is not None:
        overlay_image = draw_query_patch_marker(overlay_image, query_marker_box_xyxy)
    return heatmap_image, overlay_image


def save_image_grid(
    output_dir: Path,
    images: list[Image.Image],
    output_name: str,
    *,
    num_columns: int | None = None,
    tile_labels: list[str] | None = None,
    show_axes: bool = False,
    x_axis_label: str | None = None,
    y_axis_label: str | None = None,
) -> tuple[int, int]:
    """Save one annotated contact sheet for a list of same-sized RGB images."""
    if not images:
        raise ValueError("Expected at least one image path for grid rendering.")

    first_width, first_height = images[0].size
    if any(image.size != (first_width, first_height) for image in images):
        raise ValueError("All images in a contact sheet must share one size.")
    if tile_labels is not None and len(tile_labels) != len(images):
        raise ValueError(f"Expected one tile label per image, got {len(tile_labels)} labels for {len(images)} images.")

    grid_columns = num_columns or max(1, int(math.ceil(math.sqrt(len(images)))))
    grid_rows = int(math.ceil(len(images) / grid_columns))

    figure_width = max(4.0, float(grid_columns) * 3.0)
    figure_height = max(4.0, float(grid_rows) * 3.0)
    x_ticks = [0, first_width // 2, first_width - 1]
    y_ticks = [0, first_height // 2, first_height - 1]

    figure, axes = plt.subplots(grid_rows, grid_columns, figsize=(figure_width, figure_height), squeeze=False)
    try:
        for axis in axes.flat:
            axis.axis("off")

        for image_index, image in enumerate(images):
            row_index = image_index // grid_columns
            col_index = image_index % grid_columns
            axis = axes[row_index][col_index]
            axis.set_axis_on()
            axis.imshow(np.asarray(image.convert("RGB")), interpolation="nearest")
            if tile_labels is not None:
                axis.set_title(tile_labels[image_index], fontsize=10)
            if show_axes:
                if row_index == grid_rows - 1:
                    axis.set_xticks(x_ticks)
                    axis.set_xticklabels([str(tick) for tick in x_ticks], fontsize=7)
                    if x_axis_label is not None:
                        axis.set_xlabel(x_axis_label, fontsize=8, labelpad=2)
                else:
                    axis.set_xticks([])
                if col_index == 0:
                    axis.set_yticks(y_ticks)
                    axis.set_yticklabels([str(tick) for tick in y_ticks], fontsize=7)
                    if y_axis_label is not None:
                        axis.set_ylabel(y_axis_label, fontsize=8, labelpad=2)
                else:
                    axis.set_yticks([])
                axis.tick_params(length=2, pad=1)
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
                axis.spines["left"].set_linewidth(0.6)
                axis.spines["bottom"].set_linewidth(0.6)
            else:
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
            axis.set_xlim(0, first_width - 1)
            axis.set_ylim(first_height - 1, 0)

        figure.tight_layout(pad=0.6)
        figure.savefig(output_dir / output_name, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)

    return grid_rows, grid_columns


def render_probe_attention_maps(
    output_dir: Path,
    *,
    coords: torch.Tensor,
    payload: dict[str, object],
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
    threshold: float | None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Render shared-normalized per-head probe maps."""
    del threshold
    per_head_attention = extract_probe_attention_heads(payload)  # [H,N]
    mean_attention = per_head_attention.mean(dim=0)  # [N]
    shared_normalization_range = (
        float(per_head_attention.min().item()),
        float(per_head_attention.max().item()),
    )
    mean_grid = build_patch_attention_grid(coords, mean_attention)  # [Gh,Gw]

    shared_head_heatmaps: list[Image.Image] = []
    shared_head_overlays: list[Image.Image] = []
    head_labels = [f"Probe Head {head_idx}" for head_idx in range(int(per_head_attention.shape[0]))]
    for head_idx, head_attention in enumerate(per_head_attention, start=0):
        shared_head_heatmap, shared_head_overlay = render_attention_images(
            coords=coords,
            attention_values=head_attention,
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=overlay_alpha,
            heatmap_scaling=heatmap_scaling,
            normalization_range=shared_normalization_range,
        )
        shared_head_heatmaps.append(shared_head_heatmap)
        shared_head_overlays.append(shared_head_overlay)

    heatmap_grid_rows, heatmap_grid_cols = save_image_grid(
        output_dir,
        shared_head_heatmaps,
        "pooling-readout-heads-grid.png",
        num_columns=4 if len(per_head_attention) == 16 else None,
        tile_labels=head_labels,
        show_axes=True,
        x_axis_label="x (px)",
        y_axis_label="y (px)",
    )
    overlay_grid_rows, overlay_grid_cols = save_image_grid(
        output_dir,
        shared_head_overlays,
        "pooling-readout-heads-grid_overlay.png",
        num_columns=4 if len(per_head_attention) == 16 else None,
        tile_labels=head_labels,
        show_axes=True,
        x_axis_label="x (px)",
        y_axis_label="y (px)",
    )
    if (overlay_grid_rows, overlay_grid_cols) != (heatmap_grid_rows, heatmap_grid_cols):
        raise AssertionError("Heatmap and overlay contact sheets must use the same layout.")
    per_head_summaries = summarize_probe_attention_heads(coords, per_head_attention)

    visualization_summary: dict[str, object] = {
        "num_heads": int(per_head_attention.shape[0]),
        "heatmap_colormap": _DEFAULT_HEATMAP_COLORMAP,
        "heatmap_scaling": heatmap_scaling,
        "head_grid": {
            "heatmap": "pooling-readout-heads-grid.png",
            "overlay": "pooling-readout-heads-grid_overlay.png",
            "layout": [heatmap_grid_rows, heatmap_grid_cols],
            "ordering": list(range(int(per_head_attention.shape[0]))),
            "tile_labels": head_labels,
            "axis_mode": "original_image_pixels_bottom_row_left_col",
            "axis_labels": {"x": "x (px)", "y": "y (px)"},
            "pixel_ticks_x": [0, shared_head_heatmaps[0].size[0] // 2, shared_head_heatmaps[0].size[0] - 1],
            "pixel_ticks_y": [0, shared_head_heatmaps[0].size[1] // 2, shared_head_heatmaps[0].size[1] - 1],
            "normalization": "shared_across_all_probe_heads",
        },
        "head_statistics": per_head_summaries,
        "style_note": (
            f"Standalone heatmaps use the Matplotlib '{_DEFAULT_HEATMAP_COLORMAP}' colormap to match DINO-style "
            "visualizations more closely."
        ),
        "scaling_note": (
            "Heatmap scaling affects only visualization contrast. It does not change saved attention tensors or "
            "the saved attention tensors."
        ),
        "normalization_note": (
            "pooling-readout-heads-grid.* uses one shared normalization range across all probe heads."
        ),
        "naming_note": (
            "pooling-readout-heads-grid.png is the shared-normalization row-major contact sheet of per-head "
            "heatmaps; pooling-readout-heads-grid_overlay.png is the matching shared-normalization overlay sheet. "
            "Titles label pooling probe head indices, and original-image pixel axes are shown on the bottom row "
            "and left column."
        ),
        "interpretation_note": (
            "Pooling readout maps show where the pooling head reads from in the final encoder representation. They "
            "reflect readout structure and information routing, not object localization."
        ),
    }
    return mean_attention, mean_grid, visualization_summary


def resolve_attention_backend_from_debug_payload(payload: dict[str, object]) -> tuple[str | None, str | None]:
    """Resolve the imaginaire attention backend for one captured payload."""
    q_tensor = payload.get("q")
    k_tensor = payload.get("k")
    v_tensor = payload.get("v")
    if (
        not isinstance(q_tensor, torch.Tensor)
        or not isinstance(k_tensor, torch.Tensor)
        or not isinstance(v_tensor, torch.Tensor)
    ):
        return None, "debug payload is missing tensor Q/K/V fields"
    if q_tensor.ndim != 3 or k_tensor.ndim != 3 or v_tensor.ndim != 3:
        return None, f"expected Q/K/V with rank 3, got {q_tensor.ndim}, {k_tensor.ndim}, {v_tensor.ndim}"

    from cosmos_framework.model.attention.backends import choose_backend

    query_shape = torch.Size((1, q_tensor.shape[0], q_tensor.shape[1], q_tensor.shape[2]))  # [1,Tq,H,D]
    key_shape = torch.Size((1, k_tensor.shape[0], k_tensor.shape[1], k_tensor.shape[2]))  # [1,Tk,H,D]
    value_shape = torch.Size((1, v_tensor.shape[0], v_tensor.shape[1], v_tensor.shape[2]))  # [1,Tk,H,D]
    try:
        resolved_backend = choose_backend(
            query_shape=query_shape,
            key_shape=key_shape,
            value_shape=value_shape,
            dtype=q_tensor.dtype,
            device=q_tensor.device,
            requires_grad=False,
            is_causal=False,
            causal_type=None,
            is_varlen=True,
            deterministic=False,
            backend=None,
            raise_error=False,
        )
    except Exception as error:  # pragma: no cover - defensive metadata path
        return None, str(error)
    return resolved_backend, None


def augment_payload_with_resolved_backend(payload: dict[str, object]) -> dict[str, object]:
    """Attach the resolved imaginaire attention backend to one debug payload."""
    payload_with_backend = dict(payload)
    resolved_backend, backend_error = resolve_attention_backend_from_debug_payload(payload_with_backend)
    payload_with_backend["resolved_attention_backend"] = resolved_backend
    if backend_error is not None:
        payload_with_backend["resolved_attention_backend_error"] = backend_error
    return payload_with_backend


def get_encoder_attention_modules(model: Any) -> list[Any]:
    """Return the encoder self-attention modules in layer order."""
    if (
        not hasattr(model, "network")
        or not hasattr(model.network, "encoder")
        or not hasattr(model.network.encoder, "blocks")
    ):
        raise AttributeError("Expected a tokenizer model with model.network.encoder.blocks")
    return [block.attn for block in model.network.encoder.blocks]


def compute_tensor_drift_summary(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, object]:
    """Summarize absolute drift between two tensors in fp32."""
    reference_cpu = reference.detach().cpu().to(torch.float32)  # [*]
    candidate_cpu = candidate.detach().cpu().to(torch.float32)  # [*]
    if reference_cpu.shape != candidate_cpu.shape:
        raise ValueError(
            f"Tensor drift summary requires matching shapes, got {reference_cpu.shape} and {candidate_cpu.shape}"
        )

    abs_diff = (candidate_cpu - reference_cpu).abs()  # [*]
    max_abs_diff = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
    mean_abs_diff = float(abs_diff.mean().item()) if abs_diff.numel() > 0 else 0.0
    return {
        "shape": list(reference_cpu.shape),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
    }


def compute_per_layer_drift_summaries(
    reference_layers: list[torch.Tensor],
    candidate_layers: list[torch.Tensor],
) -> list[dict[str, object]]:
    """Summarize per-layer drift between two ordered layer-output lists."""
    if len(reference_layers) != len(candidate_layers):
        raise ValueError(
            f"Per-layer drift summaries require matching layer counts, got {len(reference_layers)} and {len(candidate_layers)}."
        )

    layer_summaries: list[dict[str, object]] = []
    for layer_idx, (reference_layer, candidate_layer) in enumerate(
        zip(reference_layers, candidate_layers, strict=True)
    ):
        summary = compute_tensor_drift_summary(reference_layer, candidate_layer)
        layer_summaries.append(
            {
                "layer_idx": layer_idx,
                **summary,
            }
        )
    return layer_summaries


def extract_drift_metric_series(layer_summaries: list[dict[str, object]], metric_name: str) -> list[float]:
    """Extract one numeric drift metric from ordered per-layer summaries."""
    metric_series: list[float] = []
    for layer_summary in layer_summaries:
        metric_value = layer_summary.get(metric_name)
        if not isinstance(metric_value, float):
            raise TypeError(f"Expected float-valued metric '{metric_name}' in layer summary, got {metric_value!r}.")
        metric_series.append(metric_value)
    return metric_series


def build_self_attention_drift_metadata(
    attention_output_drift: list[dict[str, object]],
    block_output_drift: list[dict[str, object]],
    encoder_post_layernorm_drift: dict[str, object],
    latent_drift: dict[str, object],
) -> dict[str, object]:
    """Build the rollout-relevant drift metadata bundle."""
    if not block_output_drift:
        raise ValueError("Self-attention drift metadata requires at least one block-output summary.")
    return {
        "isolated_attention_gate_max": None,
        "per_layer_attention_output_semantics": (
            "max_abs_diff of the attention module output tensor h after the to_out projection; "
            "A-matrix drift is bounded above by this value."
        ),
        "per_layer_attention_output": attention_output_drift,
        "per_layer_attention_output_max_abs": extract_drift_metric_series(attention_output_drift, "max_abs_diff"),
        "per_layer_attention_output_mean_abs": extract_drift_metric_series(attention_output_drift, "mean_abs_diff"),
        "per_layer_block_output": block_output_drift,
        "per_layer_block_output_max_abs": extract_drift_metric_series(block_output_drift, "max_abs_diff"),
        "per_layer_block_output_mean_abs": extract_drift_metric_series(block_output_drift, "mean_abs_diff"),
        "final_block_output_prenorm": block_output_drift[-1],
        "final_block_output_prenorm_max_abs": block_output_drift[-1]["max_abs_diff"],
        "encoder_post_layernorm": encoder_post_layernorm_drift,
        "encoder_post_layernorm_max_abs": encoder_post_layernorm_drift["max_abs_diff"],
        "latent": latent_drift,
        "note": (
            "encoder_post_layernorm_max_abs is amplified by the final encoder normalization and is not the "
            "rollout-trust signal; use per_layer_attention_output_max_abs."
        ),
    }


def recompute_attention_chunks_from_saved_qk(
    q_tensor: torch.Tensor,
    k_tensor: torch.Tensor,
    q_seqlen: list[int],
    kv_seqlen: list[int],
) -> list[torch.Tensor]:
    """Recompute saved attention chunks from serialized Q/K tensors."""
    if q_tensor.ndim != 3 or k_tensor.ndim != 3:
        raise ValueError(
            f"Expected saved Q/K tensors with shape [T,H,D], got {tuple(q_tensor.shape)} and {tuple(k_tensor.shape)}"
        )
    if len(q_seqlen) != len(kv_seqlen):
        raise ValueError(
            f"Recomputing saved attention requires matching segment counts, got {len(q_seqlen)} and {len(kv_seqlen)}."
        )

    q_offset = 0
    kv_offset = 0
    scale = float(q_tensor.shape[-1]) ** -0.5
    attention_chunks: list[torch.Tensor] = []
    for q_len, kv_len in zip(q_seqlen, kv_seqlen, strict=True):
        q_chunk = q_tensor[q_offset : q_offset + q_len].to(torch.float32)  # [Q,H,D]
        k_chunk = k_tensor[kv_offset : kv_offset + kv_len].to(torch.float32)  # [K,H,D]
        scores = torch.einsum("qhd,khd->qhk", q_chunk, k_chunk) * scale  # [Q,H,K]
        attention_chunks.append(torch.softmax(scores, dim=-1))  # [Q,H,K]
        q_offset += q_len
        kv_offset += kv_len

    if q_offset != q_tensor.shape[0] or kv_offset != k_tensor.shape[0]:
        raise AssertionError(
            "Saved attention recomputation consumed inconsistent token counts: "
            f"q={q_tensor.shape[0]} vs {q_offset}, k={k_tensor.shape[0]} vs {kv_offset}."
        )
    return attention_chunks


def build_self_attention_qkv_artifact(payload: dict[str, object], coords: torch.Tensor) -> dict[str, object]:
    """Build one serializable self-attention Q/K/V artifact."""
    q_tensor = payload.get("q")
    k_tensor = payload.get("k")
    v_tensor = payload.get("v")
    if (
        not isinstance(q_tensor, torch.Tensor)
        or not isinstance(k_tensor, torch.Tensor)
        or not isinstance(v_tensor, torch.Tensor)
    ):
        raise TypeError("Self-attention Q/K/V export requires tensor-valued 'q', 'k', and 'v' payload entries.")

    return {
        "mode": payload.get("mode"),
        "layer_idx": payload.get("layer_idx"),
        "q_seqlen": payload.get("q_seqlen"),
        "kv_seqlen": payload.get("kv_seqlen"),
        "i4_attn_backends": payload.get("i4_attn_backends"),
        "sparse_backend": payload.get("sparse_backend"),
        "resolved_attention_backend": payload.get("resolved_attention_backend"),
        "resolved_attention_backend_error": payload.get("resolved_attention_backend_error"),
        "coords": coords.detach().cpu(),  # [N,4]
        "q": q_tensor.detach().cpu(),  # [T,H,D]
        "k": k_tensor.detach().cpu(),  # [T,H,D]
        "v": v_tensor.detach().cpu(),  # [T,H,D]
    }


def build_self_attention_attn_artifact(payload: dict[str, object], coords: torch.Tensor) -> dict[str, object]:
    """Build one serializable self-attention attention-weight artifact."""
    attn_chunks = payload.get("attn")
    if not isinstance(attn_chunks, list) or not all(isinstance(chunk, torch.Tensor) for chunk in attn_chunks):
        raise TypeError("Self-attention weight export requires payload['attn'] to be a list of tensors.")

    return {
        "mode": payload.get("mode"),
        "layer_idx": payload.get("layer_idx"),
        "q_seqlen": payload.get("q_seqlen"),
        "kv_seqlen": payload.get("kv_seqlen"),
        "coords": coords.detach().cpu(),  # [N,4]
        "attn": [chunk.detach().cpu() for chunk in attn_chunks],  # list[[Q,H,K]]
    }


def validate_saved_self_attention_artifacts(qkv_path: Path, attn_path: Path | None) -> dict[str, object]:
    """Reload one saved self-attention artifact bundle and validate internal consistency."""
    qkv_artifact = load_torch_checkpoint(qkv_path, map_location="cpu")
    validation_summary = {
        "qkv_path": qkv_path.name,
        "attn_path": attn_path.name if attn_path is not None else None,
        "layer_idx": qkv_artifact.get("layer_idx"),
        "attn_self_consistency_max_abs_diff": None,
    }
    if attn_path is None:
        return validation_summary

    attn_artifact = load_torch_checkpoint(attn_path, map_location="cpu")
    q_tensor = qkv_artifact.get("q")
    k_tensor = qkv_artifact.get("k")
    q_seqlen = qkv_artifact.get("q_seqlen")
    kv_seqlen = qkv_artifact.get("kv_seqlen")
    saved_attn = attn_artifact.get("attn")
    if not isinstance(q_tensor, torch.Tensor) or not isinstance(k_tensor, torch.Tensor):
        raise TypeError("Saved Q/K/V artifact is missing tensor Q/K entries required for validation.")
    if not isinstance(q_seqlen, list) or not isinstance(kv_seqlen, list):
        raise TypeError("Saved Q/K/V artifact must contain list-valued q_seqlen and kv_seqlen fields.")
    if not isinstance(saved_attn, list) or not all(isinstance(chunk, torch.Tensor) for chunk in saved_attn):
        raise TypeError("Saved attention artifact must contain list-valued tensor chunks.")

    recomputed_attn = recompute_attention_chunks_from_saved_qk(q_tensor, k_tensor, q_seqlen, kv_seqlen)
    if len(recomputed_attn) != len(saved_attn):
        raise AssertionError(
            f"Saved attention chunk count mismatch, got {len(saved_attn)} vs recomputed {len(recomputed_attn)}."
        )

    max_abs_diff = 0.0
    for saved_chunk, recomputed_chunk in zip(saved_attn, recomputed_attn, strict=True):
        saved_chunk_float = saved_chunk.to(torch.float32)  # [Q,H,K]
        diff = (saved_chunk_float - recomputed_chunk).abs()  # [Q,H,K]
        chunk_max_abs_diff = float(diff.max().item()) if diff.numel() > 0 else 0.0
        max_abs_diff = max(max_abs_diff, chunk_max_abs_diff)
        torch.testing.assert_close(saved_chunk_float, recomputed_chunk, atol=1e-5, rtol=1e-5)
    validation_summary["attn_self_consistency_max_abs_diff"] = max_abs_diff
    return validation_summary


def load_saved_rollout_attention_matrices(
    export_dir: Path,
) -> tuple[torch.Tensor, list[int], list[torch.Tensor]]:
    """Load saved per-layer attention matrices for rollout rendering."""
    attn_paths = sorted(export_dir.glob("attn_layer_*.pt"))
    if not attn_paths:
        raise FileNotFoundError(f"No saved attention artifacts found under {export_dir}.")

    coords_reference: torch.Tensor | None = None
    layer_indices: list[int] = []
    attention_matrices: list[torch.Tensor] = []
    for attn_path in attn_paths:
        attn_artifact = load_torch_checkpoint(attn_path, map_location="cpu")
        coords = attn_artifact.get("coords")
        attn_chunks = attn_artifact.get("attn")
        layer_idx = attn_artifact.get("layer_idx")
        if not isinstance(coords, torch.Tensor):
            raise TypeError(f"Saved attention artifact {attn_path} is missing tensor coords.")
        if not isinstance(attn_chunks, list) or len(attn_chunks) != 1 or not isinstance(attn_chunks[0], torch.Tensor):
            raise TypeError(
                f"Saved attention artifact {attn_path} must contain exactly one tensor attention chunk for v1 rollout."
            )
        if not isinstance(layer_idx, int):
            raise TypeError(f"Saved attention artifact {attn_path} is missing integer layer_idx.")

        coords = coords.to(torch.int64)  # [N,4]
        attention_chunk = attn_chunks[0].to(torch.float32)  # [N,H,N]
        if attention_chunk.ndim != 3:
            raise ValueError(
                f"Saved attention chunk from {attn_path} must have shape [N,H,N], got {attention_chunk.shape}."
            )
        if attention_chunk.shape[0] != coords.shape[0] or attention_chunk.shape[2] != coords.shape[0]:
            raise AssertionError(
                f"Saved attention chunk from {attn_path} must match coords token count {coords.shape[0]}, "
                f"got {attention_chunk.shape}."
            )

        if coords_reference is None:
            coords_reference = coords  # [N,4]
        elif not torch.equal(coords_reference, coords):
            raise AssertionError(f"Rollout requires identical coords across layers, but {attn_path} differs.")

        attention_matrix = attention_chunk.mean(dim=1)  # [N,N]
        layer_indices.append(layer_idx)
        attention_matrices.append(attention_matrix)  # [N,N]

    if coords_reference is None:
        raise RuntimeError("Rollout loading expected at least one coords tensor.")
    return coords_reference, layer_indices, attention_matrices


def compute_attention_rollout(
    attention_matrices: list[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, object]]:
    """Compute Abnar-Zuidema rollout from head-averaged per-layer attention matrices."""
    if not attention_matrices:
        raise ValueError("Rollout computation requires at least one attention matrix.")

    num_tokens = int(attention_matrices[0].shape[0])
    identity = torch.eye(num_tokens, dtype=torch.float32)  # [N,N]
    rollout = identity.clone()  # [N,N]
    max_input_row_sum_deviation = 0.0
    for attention_matrix in attention_matrices:
        if (
            attention_matrix.ndim != 2
            or attention_matrix.shape[0] != num_tokens
            or attention_matrix.shape[1] != num_tokens
        ):
            raise ValueError(
                "Rollout expects square attention matrices with a consistent token count, "
                f"got {tuple(attention_matrix.shape)}."
            )
        input_row_sums = attention_matrix.sum(dim=-1)  # [N]
        input_row_sum_deviation = (input_row_sums - 1.0).abs().max().item()
        max_input_row_sum_deviation = max(max_input_row_sum_deviation, float(input_row_sum_deviation))
        rollout_factor = 0.5 * (attention_matrix + identity)  # [N,N]
        rollout = rollout @ rollout_factor  # [N,N]

    rollout_row_sums = rollout.sum(dim=-1)  # [N]
    rollout_row_sum_deviation_max = float((rollout_row_sums - 1.0).abs().max().item())
    if rollout_row_sum_deviation_max > 1e-4:
        raise AssertionError(
            f"Rollout must stay row-stochastic within 1e-4, got max deviation {rollout_row_sum_deviation_max:.6f}."
        )
    rollout_metadata = {
        "rollout_regime": "fp32_debug_path",
        "num_layers": len(attention_matrices),
        "input_row_sum_deviation_max": max_input_row_sum_deviation,
        "row_sum_deviation_max": rollout_row_sum_deviation_max,
        "formula": "Abnar-Zuidema: head-average first, then A_tilde = 0.5 * (A + I), then R = prod_l A_tilde_l",
    }
    return rollout, rollout_metadata


def reduce_attention_matrix_to_mean_received_attention(attention_matrix: torch.Tensor) -> torch.Tensor:
    """Reduce one `[N,N]` attention matrix into one patch score by averaging received attention."""
    if attention_matrix.ndim != 2 or attention_matrix.shape[0] != attention_matrix.shape[1]:
        raise ValueError(f"Expected attention matrix with shape [N,N], got {tuple(attention_matrix.shape)}.")
    mean_received_attention = attention_matrix.mean(dim=0)  # [N]
    return mean_received_attention


def reduce_rollout_to_mean_received_attention(rollout: torch.Tensor) -> torch.Tensor:
    """Reduce one rollout matrix into one patch score per token by averaging received attention."""
    return reduce_attention_matrix_to_mean_received_attention(rollout)


def get_patch_token_index(coords: torch.Tensor, patch_y: int, patch_x: int) -> int:
    """Resolve one `(y, x)` image patch coordinate into its token index."""
    coords_cpu = coords.detach().cpu().to(torch.int64)  # [N,4]
    if coords_cpu.ndim != 2 or coords_cpu.shape[1] != 4:
        raise ValueError(f"Expected coords with shape [N,4], got {tuple(coords_cpu.shape)}.")
    matching_tokens = (
        (coords_cpu[:, 0] == 0)
        & (coords_cpu[:, 1] == patch_y)
        & (coords_cpu[:, 2] == patch_x)
        & (coords_cpu[:, 3] == 0)
    )  # [N]
    matching_indices = matching_tokens.nonzero(as_tuple=True)[0]  # [M]
    if matching_indices.numel() != 1:
        raise ValueError(
            f"Expected exactly one patch token at (y={patch_y}, x={patch_x}), got {matching_indices.numel()} matches."
        )
    return int(matching_indices.item())


def render_saved_self_attention_rollout(
    output_dir: Path,
    *,
    coords: torch.Tensor,
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
    query_selection: AttentionQuerySelection | None = None,
) -> dict[str, object]:
    """Render rollout visualizations from saved self-attention artifacts."""
    export_dir = output_dir / "encoder_self_attention"
    coords_saved, layer_indices, attention_matrices = load_saved_rollout_attention_matrices(export_dir)
    if not torch.equal(coords_saved, coords.detach().cpu().to(torch.int64)):
        raise AssertionError("Saved rollout coords must match the current encoder coords.")

    rollout_matrix, rollout_metadata = compute_attention_rollout(attention_matrices)
    mean_received_attention = reduce_rollout_to_mean_received_attention(rollout_matrix)  # [N]
    mean_received_artifacts = render_attention_values(
        output_dir,
        "patch_self_attn_rollout_mean_received",
        coords=coords_saved,
        attention_values=mean_received_attention,
        preprocess=preprocess,
        original_image=original_image,
        overlay_alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
    )

    last_layer_attention = attention_matrices[-1]  # [N,N]
    last_layer_mean_received_attention = reduce_attention_matrix_to_mean_received_attention(last_layer_attention)  # [N]
    last_layer_artifacts = render_attention_values(
        output_dir,
        "patch_self_attn_last_layer_mean_received",
        coords=coords_saved,
        attention_values=last_layer_mean_received_attention,
        preprocess=preprocess,
        original_image=original_image,
        overlay_alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
    )

    rollout_artifact = {
        "coords": coords_saved,  # [N,4]
        "layer_indices": layer_indices,
        "rollout": rollout_matrix,  # [N,N]
        "mean_received_attention": mean_received_attention,  # [N]
        "last_layer_mean_received_attention": last_layer_mean_received_attention,  # [N]
        **rollout_metadata,
    }
    torch.save(rollout_artifact, output_dir / "encoder_self_attention" / "rollout_matrix.pt")

    rollout_summary: dict[str, object] = {
        **rollout_metadata,
        "layer_indices": layer_indices,
        "artifacts": {
            "rollout_matrix": "encoder_self_attention/rollout_matrix.pt",
            "mean_received_heatmap": mean_received_artifacts["heatmap"],
            "mean_received_overlay": mean_received_artifacts["overlay"],
        },
        "reduction": "mean_received_over_queries",
        "heatmap_scaling": heatmap_scaling,
        "interpretation_note": (
            "Rollout maps show cumulative attention flow through the encoder stack. Peaks indicate where "
            "information propagated, not what the model considers semantically important or what matters for reconstruction."
        ),
        "last_layer_mean_received": {
            "layer_idx": layer_indices[-1],
            "artifacts": last_layer_artifacts,
            "reduction": "mean_received_over_queries",
        },
    }

    if query_selection is not None:
        query_marker_box_xyxy = compute_query_patch_box_in_original_image(
            coords_saved,
            query_selection.token_index,
            preprocess,
        )
        query_rollout_attention = rollout_matrix[query_selection.token_index].clone()  # [N]
        query_rollout_attention_zeroed = query_rollout_attention.clone()  # [N]
        query_rollout_attention_zeroed[query_selection.token_index] = 0.0  # [N]
        query_suffix = (
            f"{query_selection.mode}_srcy{query_selection.input_y:02d}_srcx{query_selection.input_x:02d}"
            f"_patchy{query_selection.patch_y:02d}_patchx{query_selection.patch_x:02d}"
        )
        raw_artifacts = render_attention_values(
            output_dir,
            f"patch_self_attn_rollout_query_{query_suffix}_raw",
            coords=coords_saved,
            attention_values=query_rollout_attention,
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=overlay_alpha,
            heatmap_scaling=heatmap_scaling,
            query_marker_box_xyxy=query_marker_box_xyxy,
        )
        zeroed_artifacts = render_attention_values(
            output_dir,
            f"patch_self_attn_rollout_query_{query_suffix}_nondiagonal",
            coords=coords_saved,
            attention_values=query_rollout_attention_zeroed,
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=overlay_alpha,
            heatmap_scaling=heatmap_scaling,
            query_marker_box_xyxy=query_marker_box_xyxy,
        )
        rollout_summary["query"] = {
            "mode": query_selection.mode,
            "input_y": query_selection.input_y,
            "input_x": query_selection.input_x,
            "patch_y": query_selection.patch_y,
            "patch_x": query_selection.patch_x,
            "token_index": query_selection.token_index,
            "marker_box_xyxy": list(query_marker_box_xyxy),
            "raw": {
                "diagonal_handling": "raw",
                **raw_artifacts,
            },
            "zero_diagonal": {
                "diagonal_handling": "zeroed",
                **zeroed_artifacts,
            },
        }

    return rollout_summary


def _build_tensor_output_capture_wrapper(
    original_forward: Any,
    output_storage: list[torch.Tensor | None],
    layer_idx: int,
) -> Any:
    """Wrap one tensor fast-path method so its output is captured on CPU."""

    def wrapped_forward(
        feats: torch.Tensor,
        q_seqlen: list[int],
        cu_seqlens_q: torch.Tensor,
        max_q_seqlen: int,
        q_freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = original_forward(
            feats,
            q_seqlen=q_seqlen,
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=max_q_seqlen,
            q_freqs_cis=q_freqs_cis,
        )  # [T,C]
        output_storage[layer_idx] = output.detach().cpu().to(torch.float32)  # [T,C]
        return output

    return wrapped_forward


@torch.inference_mode()
def capture_encoder_execution_trace(
    model: Any,
    image_batch: torch.Tensor,
    *,
    enable_debug: bool,
    store_attn: bool,
) -> tuple[
    torch.Tensor,
    list[dict[str, object]],
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """Run one encoder pass and capture per-layer attention/block outputs."""
    blocks = list(model.network.encoder.blocks)
    attention_modules = get_encoder_attention_modules(model)
    original_block_forwards = [block.forward_tensor_no_cache for block in blocks]
    original_attention_forwards = [attention_module.forward_tensor_no_cache for attention_module in attention_modules]
    attention_outputs: list[torch.Tensor | None] = [None] * len(blocks)
    block_outputs: list[torch.Tensor | None] = [None] * len(blocks)

    for layer_idx, (block, attention_module) in enumerate(zip(blocks, attention_modules, strict=True)):
        attention_module.forward_tensor_no_cache = _build_tensor_output_capture_wrapper(
            original_attention_forwards[layer_idx],
            attention_outputs,
            layer_idx,
        )
        block.forward_tensor_no_cache = _build_tensor_output_capture_wrapper(
            original_block_forwards[layer_idx],
            block_outputs,
            layer_idx,
        )
        attention_module.set_debug_capture(
            enable_debug,
            store_qkv=True,
            store_attn=store_attn,
            assert_single_segment=True,
        )

    try:
        latent, _, encoder_hidden = model.network.encode(
            image_batch,
            normalize=True,
            compute_image_feat=False,
        )
        coords = encoder_hidden.coords[:, 1:].detach().cpu()  # [N,4]
        layer_payloads: list[dict[str, object]] = []
        if enable_debug:
            for expected_layer_idx, attention_module in enumerate(attention_modules):
                payload = attention_module.get_last_attention_debug()
                if payload is None:
                    raise RuntimeError(
                        f"Expected self-attention payload for encoder layer {expected_layer_idx}, got None."
                    )
                if payload.get("mode") != "self_tensor_no_cache":
                    raise RuntimeError(
                        f"Expected self_tensor_no_cache payload for encoder layer {expected_layer_idx}, got {payload.get('mode')}."
                    )
                if payload.get("layer_idx") != expected_layer_idx:
                    raise AssertionError(
                        f"Expected layer_idx={expected_layer_idx} in self-attention payload, got {payload.get('layer_idx')}."
                    )
                key_tensor = payload.get("k")
                if isinstance(key_tensor, torch.Tensor) and key_tensor.shape[0] != coords.shape[0]:
                    raise AssertionError(
                        f"Encoder layer {expected_layer_idx} payload has {key_tensor.shape[0]} key tokens, "
                        f"but encoder coords contain {coords.shape[0]} patches."
                    )
                layer_payloads.append(augment_payload_with_resolved_backend(payload))
    finally:
        for layer_idx, (block, attention_module) in enumerate(zip(blocks, attention_modules, strict=True)):
            block.forward_tensor_no_cache = original_block_forwards[layer_idx]
            attention_module.forward_tensor_no_cache = original_attention_forwards[layer_idx]
            attention_module.set_debug_capture(False)

    if any(output is None for output in attention_outputs):
        raise RuntimeError("Expected all encoder attention outputs to be captured during execution tracing.")
    if any(output is None for output in block_outputs):
        raise RuntimeError("Expected all encoder block outputs to be captured during execution tracing.")

    return (
        coords,
        layer_payloads,
        latent.feats.detach().cpu(),  # [N,Cz]
        encoder_hidden.feats.detach().cpu(),  # [N,Ce]
        [output for output in attention_outputs if output is not None],
        [output for output in block_outputs if output is not None],
    )


def save_encoder_self_attention_artifacts(
    output_dir: Path,
    coords: torch.Tensor,
    layer_payloads: list[dict[str, object]],
    *,
    store_attn: bool,
) -> list[dict[str, object]]:
    """Save per-layer encoder self-attention artifacts and validate them on disk."""
    export_dir = output_dir / "encoder_self_attention"
    export_dir.mkdir(parents=True, exist_ok=True)

    artifact_summaries: list[dict[str, object]] = []
    for layer_payload in layer_payloads:
        layer_idx = layer_payload.get("layer_idx")
        if not isinstance(layer_idx, int):
            raise TypeError(f"Expected integer layer_idx in payload, got {layer_idx!r}.")

        qkv_artifact = build_self_attention_qkv_artifact(layer_payload, coords)
        qkv_path = export_dir / f"qkv_layer_{layer_idx:02d}.pt"
        torch.save(qkv_artifact, qkv_path)

        attn_path: Path | None = None
        if store_attn:
            attn_artifact = build_self_attention_attn_artifact(layer_payload, coords)
            attn_path = export_dir / f"attn_layer_{layer_idx:02d}.pt"
            torch.save(attn_artifact, attn_path)

        validation_summary = validate_saved_self_attention_artifacts(qkv_path, attn_path)
        artifact_summaries.append(
            {
                "layer_idx": layer_idx,
                "resolved_attention_backend": layer_payload.get("resolved_attention_backend"),
                "resolved_attention_backend_error": layer_payload.get("resolved_attention_backend_error"),
                **validation_summary,
            }
        )
    return artifact_summaries


@torch.inference_mode()
def capture_probe_attention_debug(
    model: Any,
    image_batch: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, object], torch.Tensor, Any]:  # returns ([N,4], payload, [1,D], encoder_hidden)
    """Run one encode pass with pooling-head debug capture enabled."""
    if not hasattr(model, "network") or not hasattr(model.network, "encoder"):
        raise AttributeError("Expected a tokenizer model with model.network.encoder")
    if not hasattr(model.network.encoder, "head") or not hasattr(model.network.encoder.head, "attention"):
        raise AttributeError("Expected encoder.head.attention for probe visualization.")

    attention_module = model.network.encoder.head.attention
    attention_module.set_debug_capture(
        True,
        store_qkv=True,
        store_attn=True,
        assert_single_segment=True,
    )
    try:
        _, image_feat, encoder_hidden = model.network.encode(
            image_batch,
            normalize=True,
            compute_image_feat=True,
        )
        payload = attention_module.get_last_attention_debug()
    finally:
        attention_module.set_debug_capture(False)

    if image_feat is None:
        raise RuntimeError("Probe-attention visualization requires compute_image_feat=True to exercise pooling head.")
    if payload is None:
        raise RuntimeError("Expected probe-attention debug payload, but capture returned None.")

    coords = encoder_hidden.coords[:, 1:].detach().cpu()  # [N,4]
    key_tensor = payload.get("k")
    if isinstance(key_tensor, torch.Tensor) and key_tensor.shape[0] != coords.shape[0]:
        raise AssertionError(
            f"Probe payload has {key_tensor.shape[0]} key tokens, but encoder coords contain {coords.shape[0]} patches."
        )
    return coords, payload, image_feat.detach().cpu(), encoder_hidden


def slugify_artifact_name(text: str) -> str:
    """Convert one human-readable label into a filesystem-friendly slug."""
    collapsed_text = re.sub(r"[^a-z0-9]+", "-", text.strip().lower())
    slug = collapsed_text.strip("-")
    return slug or "prompt"


def slugify_float_for_artifact(value: float) -> str:
    """Convert one float into one short filesystem-friendly slug."""
    formatted_value = f"{float(value):.4f}".rstrip("0").rstrip(".")
    if "." in formatted_value:
        formatted_value = formatted_value.replace(".", "p")
    return formatted_value.replace("-", "m")


def get_prompt_text_encoder(model: Any) -> Any:
    """Return the SigLIP2 text encoder, loading it locally on demand when needed."""
    text_encoder = getattr(model.network, "text_encoder", None) or getattr(model, "_text_encoder", None)
    if text_encoder is not None:
        return text_encoder

    from transformers import Siglip2Model

    device = next(model.network.encoder.parameters()).device
    hf_cache_dir = os.environ.get("HF_HOME")
    pretrained_model_name = (
        getattr(model.network, "pretrained_model_name", None) or "google/siglip2-so400m-patch16-naflex"
    )
    logging.info(f"Loading SigLIP2 text encoder from {pretrained_model_name} for prompt-conditioned visualization...")
    pretrained_model = Siglip2Model.from_pretrained(
        pretrained_model_name,
        cache_dir=hf_cache_dir,
        local_files_only=True,
    )
    model._text_encoder = pretrained_model.text_model.to(device)
    model._text_encoder.requires_grad_(False)
    model._text_encoder.eval()
    return model._text_encoder


def get_prompt_text_tokenizer(model: Any) -> Any:
    """Return the SigLIP2 text tokenizer used for semantic prompts."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import TextTokenizer

    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        tokenizer = TextTokenizer(tokenizer_name="siglip2")
        model.tokenizer = tokenizer
    return tokenizer


def build_prompt_embedding_specs(
    model: Any,
    *,
    prompt_classes: list[str] | None,
    prompt_texts: list[str] | None,
) -> list[PromptEmbeddingSpec]:
    """Build normalized text embeddings for class-like and raw-text prompts."""
    prompt_specs: list[PromptEmbeddingSpec] = []
    prompt_index = 0

    if prompt_classes:
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import imagenet_templates

        zeroshot_weights = (
            model.init_zeroshot_classifier(prompt_classes, imagenet_templates).detach().to(torch.float32)
        )  # [D,P]
        for class_index, class_label in enumerate(prompt_classes):
            class_embedding = zeroshot_weights[:, class_index].clone()  # [D]
            prompt_specs.append(
                PromptEmbeddingSpec(
                    mode="class",
                    label=class_label,
                    display_label=f"Class: {class_label}",
                    artifact_slug=f"{prompt_index:02d}-class-{slugify_artifact_name(class_label)}",
                    embedding=class_embedding,
                    template_count=len(imagenet_templates),
                )
            )
            prompt_index += 1

    if prompt_texts:
        tokenizer = get_prompt_text_tokenizer(model)
        text_encoder = get_prompt_text_encoder(model)
        device = next(model.network.encoder.parameters()).device
        with torch.no_grad():
            token_ids = tokenizer(prompt_texts).to(device)  # [P,L]
            if hasattr(model.network, "encode_text") and getattr(model.network, "text_encoder", None) is not None:
                text_embeddings = (
                    model.network.encode_text(token_ids, normalize=True).detach().to(torch.float32)
                )  # [P,D]
            else:
                text_outputs = text_encoder(token_ids)
                text_embeddings = F.normalize(text_outputs.pooler_output, dim=-1).detach().to(torch.float32)  # [P,D]
        for text_index, prompt_text in enumerate(prompt_texts):
            prompt_specs.append(
                PromptEmbeddingSpec(
                    mode="text",
                    label=prompt_text,
                    display_label=f"Text: {prompt_text}",
                    artifact_slug=f"{prompt_index:02d}-text-{slugify_artifact_name(prompt_text)}",
                    embedding=text_embeddings[text_index].clone(),  # [D]
                    template_count=1,
                )
            )
            prompt_index += 1

    return prompt_specs


@torch.inference_mode()
def capture_teacher_encoder_prompt_baseline(
    model: Any,
    image_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, Any]:  # returns ([N,4], [1,C], SparseTensor)
    """Encode one image with the frozen internal teacher encoder for prompt-baseline maps."""
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import batch_tensor_to_sparse

    teacher_encoder = getattr(model.network, "teacher_encoder", None)
    if teacher_encoder is None:
        raise AttributeError("Expected model.network.teacher_encoder for teacher prompt baselines.")

    patch_size = tuple(getattr(model.network, "patch_size", (1, 16, 16)))
    sparse_input = batch_tensor_to_sparse(image_batch, patch_size)  # [N,Cin] sparse tensor
    teacher_hidden, teacher_pooled_feature, _ = teacher_encoder(sparse_input)  # [N,C], [1,C], kv_cache
    teacher_coords = teacher_hidden.coords[:, 1:].detach().cpu()  # [N,4]
    teacher_image_feat = F.normalize(teacher_pooled_feature.to(torch.float32), dim=-1).detach().cpu()  # [1,C]
    return teacher_coords, teacher_image_feat, teacher_hidden


def compute_patch_text_alignment_from_patch_features(
    patch_features: torch.Tensor,
    *,
    coords: torch.Tensor,
    prompt_spec: PromptEmbeddingSpec,
) -> PatchTextAlignmentResult:
    """Compute one patch-text cosine map from one `[N,C]` patch-feature tensor."""
    patch_features = patch_features.detach().cpu().to(torch.float32)  # [N,C]
    if patch_features.ndim != 2:
        raise ValueError(f"Expected final encoder patch features with shape [N,C], got {tuple(patch_features.shape)}.")

    prompt_embedding = prompt_spec.embedding.detach().cpu().to(torch.float32)  # [C]
    if patch_features.shape[-1] != prompt_embedding.shape[0]:
        raise ValueError(
            f"Expected prompt embedding dim {patch_features.shape[-1]} to match patch feature dim, "
            f"got {prompt_embedding.shape[0]}."
        )

    normalized_patch_features = F.normalize(patch_features, dim=-1)  # [N,C]
    patch_cosine_similarity = normalized_patch_features @ prompt_embedding  # [N]
    positive_patch_similarity = patch_cosine_similarity.clamp(min=0.0)  # [N]
    return PatchTextAlignmentResult(
        spec=prompt_spec,
        patch_cosine_similarity=patch_cosine_similarity,  # [N]
        positive_patch_similarity=positive_patch_similarity,  # [N]
        top_positive_patch_coordinates=summarize_top_patch_coordinates(coords, positive_patch_similarity, top_k=8),
    )


def compute_patch_text_alignment_from_final_features(
    model: Any,
    encoder_hidden: Any,
    *,
    coords: torch.Tensor,
    prompt_spec: PromptEmbeddingSpec,
) -> PatchTextAlignmentResult:
    """Compute one patch-text alignment map via the full pooling-head per-patch transform."""
    pooling_head = model.network.encoder.head
    return compute_patch_text_alignment_from_pooling_head(
        pooling_head,
        encoder_hidden,
        coords=coords,
        prompt_spec=prompt_spec,
    )


def compute_patch_text_alignment_from_pooling_head(
    pooling_head: Any,
    encoder_hidden: Any,
    *,
    coords: torch.Tensor,
    prompt_spec: PromptEmbeddingSpec,
) -> PatchTextAlignmentResult:
    """Compute one patch-text alignment map from one explicit pooling head."""
    attention_module = pooling_head.attention
    module_parameter = next(attention_module.parameters())
    module_device = module_parameter.device
    module_dtype = module_parameter.dtype
    with torch.no_grad():
        patch_features = encoder_hidden.feats.detach().to(device=module_device, dtype=module_dtype)  # [N,C]
        kv_features = attention_module.to_kv(patch_features)  # [N,2C]
        _, value_features = kv_features.chunk(2, dim=-1)  # [N,C]
        attention_output_features = attention_module.to_out(value_features)  # [N,C]
        normalized_output_features = pooling_head.layernorm(attention_output_features)  # [N,C]
        mlp_output_features = pooling_head.mlp.forward_tensor(normalized_output_features)  # [N,C]
        aligned_patch_features = (
            (attention_output_features + mlp_output_features).detach().cpu().to(torch.float32)
        )  # [N,C]
    return compute_patch_text_alignment_from_patch_features(
        aligned_patch_features,  # [N,C]
        coords=coords,
        prompt_spec=prompt_spec,
    )


def summarize_patch_text_alignment_signal(
    patch_cosine_similarity: torch.Tensor,
    positive_patch_similarity: torch.Tensor,
) -> dict[str, float]:
    """Summarize absolute prompt strength for one patch-text alignment map."""
    cosine_cpu = patch_cosine_similarity.detach().cpu().to(torch.float32)  # [N]
    positive_cpu = positive_patch_similarity.detach().cpu().to(torch.float32)  # [N]
    sorted_positive_values, _ = torch.sort(positive_cpu, descending=True)  # [N]
    max_positive_cosine = float(sorted_positive_values[0].item()) if sorted_positive_values.numel() > 0 else 0.0
    second_positive_cosine = float(sorted_positive_values[1].item()) if sorted_positive_values.numel() > 1 else 0.0
    mean_positive_cosine = (
        float(positive_cpu[positive_cpu > 0.0].mean().item()) if bool((positive_cpu > 0.0).any().item()) else 0.0
    )
    max_negative_magnitude = float(cosine_cpu.clamp(max=0.0).abs().max().item()) if cosine_cpu.numel() > 0 else 0.0
    signal_to_negative_ratio = max_positive_cosine / max(max_negative_magnitude, 1e-8)
    signal_to_second_peak_ratio = max_positive_cosine / max(second_positive_cosine, 1e-8)
    return {
        "max_positive_cosine": max_positive_cosine,
        "mean_positive_cosine": mean_positive_cosine,
        "second_positive_cosine": second_positive_cosine,
        "max_negative_magnitude": max_negative_magnitude,
        "signal_to_negative_ratio": signal_to_negative_ratio,
        "signal_to_second_peak_ratio": signal_to_second_peak_ratio,
    }


def render_patch_text_alignment_maps(
    output_dir: Path,
    *,
    coords: torch.Tensor,
    prompt_results: list[PatchTextAlignmentResult],
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    overlay_alpha: float,
    heatmap_scaling: str,
    grid_prefix: str,
    method_description: str,
    feature_source: str,
    absolute_threshold: float | None = None,
) -> dict[str, object]:
    """Render grid-level patch-text cosine maps from final encoder patch features."""
    if not prompt_results:
        return {}

    positive_maxima = [float(prompt_result.positive_patch_similarity.max().item()) for prompt_result in prompt_results]
    global_positive_max = max(positive_maxima) if positive_maxima else 0.0  # scalar
    normalization_range = (0.0, global_positive_max if global_positive_max > 0.0 else 1.0)

    prompt_summaries: list[dict[str, object]] = []
    heatmap_images: list[Image.Image] = []
    overlay_images: list[Image.Image] = []
    threshold_heatmap_images: list[Image.Image] = []
    threshold_overlay_images: list[Image.Image] = []
    tile_labels: list[str] = []
    threshold_slug = slugify_float_for_artifact(absolute_threshold) if absolute_threshold is not None else None
    for prompt_result in prompt_results:
        heatmap_image, overlay_image = render_attention_images(
            coords=coords,
            attention_values=prompt_result.positive_patch_similarity,  # [N]
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=overlay_alpha,
            heatmap_scaling=heatmap_scaling,
            normalization_range=normalization_range,
        )
        heatmap_images.append(heatmap_image)
        overlay_images.append(overlay_image)
        tile_labels.append(prompt_result.spec.display_label)
        prompt_signal = summarize_patch_text_alignment_signal(
            prompt_result.patch_cosine_similarity,  # [N]
            prompt_result.positive_patch_similarity,  # [N]
        )
        prompt_summary: dict[str, object] = {
            "mode": prompt_result.spec.mode,
            "label": prompt_result.spec.label,
            "display_label": prompt_result.spec.display_label,
            "artifact_slug": prompt_result.spec.artifact_slug,
            "template_count": prompt_result.spec.template_count,
            "top_positive_patch_coordinates": prompt_result.top_positive_patch_coordinates,
            "cosine_similarity_stats": {
                "min": float(prompt_result.patch_cosine_similarity.min().item()),
                "max": float(prompt_result.patch_cosine_similarity.max().item()),
                "mean": float(prompt_result.patch_cosine_similarity.mean().item()),
                "positive_sum": float(prompt_result.positive_patch_similarity.sum().item()),
                "positive_max": float(prompt_result.positive_patch_similarity.max().item()),
            },
            "prompt_signal": prompt_signal,
        }
        if absolute_threshold is not None:
            thresholded_similarity = torch.where(
                prompt_result.positive_patch_similarity >= float(absolute_threshold),
                prompt_result.positive_patch_similarity,
                torch.zeros_like(prompt_result.positive_patch_similarity),
            )  # [N]
            threshold_heatmap_image, threshold_overlay_image = render_attention_images(
                coords=coords,
                attention_values=thresholded_similarity,  # [N]
                preprocess=preprocess,
                original_image=original_image,
                overlay_alpha=overlay_alpha,
                heatmap_scaling=heatmap_scaling,
                normalization_range=normalization_range,
            )
            threshold_heatmap_images.append(threshold_heatmap_image)
            threshold_overlay_images.append(threshold_overlay_image)
            prompt_summary["absolute_threshold"] = {
                "threshold": float(absolute_threshold),
                "num_positive_patches": int((thresholded_similarity > 0.0).sum().item()),
                "top_thresholded_patch_coordinates": summarize_top_patch_coordinates(
                    coords, thresholded_similarity, top_k=8
                ),
            }
        prompt_summaries.append(prompt_summary)

    grid_rows = 1
    grid_cols = len(prompt_results)
    if len(prompt_results) > 1:
        grid_rows, grid_cols = save_image_grid(
            output_dir,
            heatmap_images,
            f"{grid_prefix}.png",
            tile_labels=tile_labels,
            show_axes=True,
            x_axis_label="x (px)",
            y_axis_label="y (px)",
        )
        save_image_grid(
            output_dir,
            overlay_images,
            f"{grid_prefix}_overlay.png",
            num_columns=grid_cols,
            tile_labels=tile_labels,
            show_axes=True,
            x_axis_label="x (px)",
            y_axis_label="y (px)",
        )
        if absolute_threshold is not None:
            save_image_grid(
                output_dir,
                threshold_heatmap_images,
                f"{grid_prefix}_absthresh-{threshold_slug}.png",
                num_columns=grid_cols,
                tile_labels=tile_labels,
                show_axes=True,
                x_axis_label="x (px)",
                y_axis_label="y (px)",
            )
            save_image_grid(
                output_dir,
                threshold_overlay_images,
                f"{grid_prefix}_absthresh-{threshold_slug}_overlay.png",
                num_columns=grid_cols,
                tile_labels=tile_labels,
                show_axes=True,
                x_axis_label="x (px)",
                y_axis_label="y (px)",
            )

    summary: dict[str, object] = {
        "method": method_description,
        "feature_source": feature_source,
        "target_note": (
            "Visualization renders ReLU(cosine) so only positively aligned patch-text similarities appear in the "
            "heatmap. Signed cosine statistics are retained in metadata."
        ),
        "normalization_note": (
            "All patch-text alignment maps in one run share a common [0,max_positive_cosine] normalization range."
        ),
        "shared_positive_normalization_range": list(normalization_range),
        "prompts": prompt_summaries,
    }
    if len(prompt_results) > 1:
        summary["grid"] = {
            "heatmap": f"{grid_prefix}.png",
            "overlay": f"{grid_prefix}_overlay.png",
            "layout": [grid_rows, grid_cols],
            "tile_labels": tile_labels,
            "axis_mode": "original_image_pixels_bottom_row_left_col",
        }
        if absolute_threshold is not None:
            summary["absolute_threshold_grid"] = {
                "threshold": float(absolute_threshold),
                "heatmap": f"{grid_prefix}_absthresh-{threshold_slug}.png",
                "overlay": f"{grid_prefix}_absthresh-{threshold_slug}_overlay.png",
                "layout": [grid_rows, grid_cols],
                "tile_labels": tile_labels,
                "axis_mode": "original_image_pixels_bottom_row_left_col",
            }
    return summary


def select_primary_patch_text_alignment_result(prompt_results: list[PatchTextAlignmentResult]) -> int:
    """Select the primary prompt index for one comparison panel."""
    if not prompt_results:
        raise ValueError("Expected at least one prompt result to select a primary prompt.")
    ranked_indices = sorted(
        range(len(prompt_results)),
        key=lambda index: (
            float(prompt_results[index].positive_patch_similarity.max().item()),
            float(prompt_results[index].positive_patch_similarity.sum().item()),
        ),
        reverse=True,
    )
    return ranked_indices[0]


def render_comparison_panel(
    output_dir: Path,
    *,
    coords: torch.Tensor,
    preprocess: ImageResizeCropMetadata,
    original_image: Image.Image,
    patch_text_alignment_result: PatchTextAlignmentResult,
    siglip2_patch_text_alignment_result: PatchTextAlignmentResult | None,
    reconstruction_sensitivity_result: ReconstructionSensitivityResult,
    overlay_alpha: float,
    heatmap_scaling: str = _DEFAULT_HEATMAP_SCALING,
) -> dict[str, object]:
    """Render one compact side-by-side panel for semantics and reconstruction."""
    positive_max_values = [float(patch_text_alignment_result.positive_patch_similarity.max().item())]
    if siglip2_patch_text_alignment_result is not None:
        positive_max_values.append(float(siglip2_patch_text_alignment_result.positive_patch_similarity.max().item()))
    patch_text_alignment_normalization = (0.0, max(positive_max_values))

    _, trained_overlay = render_attention_images(
        coords=coords,
        attention_values=patch_text_alignment_result.positive_patch_similarity,  # [N]
        preprocess=preprocess,
        original_image=original_image,
        overlay_alpha=overlay_alpha,
        heatmap_scaling=heatmap_scaling,
        normalization_range=patch_text_alignment_normalization,
    )
    comparison_images = [original_image.convert("RGB"), trained_overlay]  # list[Image]
    comparison_labels = [
        "Original",
        f"Patch-Text Alignment\n{patch_text_alignment_result.spec.display_label}",
    ]

    if siglip2_patch_text_alignment_result is not None:
        _, siglip2_overlay = render_attention_images(
            coords=coords,
            attention_values=siglip2_patch_text_alignment_result.positive_patch_similarity,  # [N]
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=overlay_alpha,
            heatmap_scaling=heatmap_scaling,
            normalization_range=patch_text_alignment_normalization,
        )
        comparison_images.append(siglip2_overlay)
        comparison_labels.append(
            f"SigLIP2 Patch-Text Alignment\n{siglip2_patch_text_alignment_result.spec.display_label}"
        )

    reconstruction_path = output_dir / "reconstruction.png"
    if not reconstruction_path.is_file():
        raise FileNotFoundError("Expected reconstruction.png to exist before rendering the comparison panel.")
    comparison_images.append(
        Image.open(reconstruction_path).convert("RGB").resize(original_image.size, resample=Image.Resampling.BILINEAR)
    )
    comparison_labels.append("Reconstruction")

    sensitivity_overlay_path = output_dir / "reconstruction-sensitivity_overlay.png"
    if not sensitivity_overlay_path.is_file():
        raise FileNotFoundError(
            "Expected reconstruction-sensitivity_overlay.png to exist before rendering the comparison panel."
        )
    comparison_images.append(Image.open(sensitivity_overlay_path).convert("RGB"))
    comparison_labels.append("Recon Sensitivity\nOverlay")

    reconstruction_error_overlay_path = output_dir / "reconstruction_error_overlay.png"
    if not reconstruction_error_overlay_path.is_file():
        raise FileNotFoundError(
            "Expected reconstruction_error_overlay.png to exist before rendering the comparison panel."
        )
    comparison_images.append(Image.open(reconstruction_error_overlay_path).convert("RGB"))
    comparison_labels.append("Recon Error\nOverlay")

    panel_output_name = "comparison-panel.png"
    panel_rows, panel_cols = save_image_grid(
        output_dir,
        comparison_images,
        panel_output_name,
        num_columns=3,
        tile_labels=comparison_labels,
        show_axes=False,
    )
    return {
        "artifact": panel_output_name,
        "layout": [panel_rows, panel_cols],
        "selected_prompt": {
            "label": patch_text_alignment_result.spec.label,
            "display_label": patch_text_alignment_result.spec.display_label,
            "artifact_slug": patch_text_alignment_result.spec.artifact_slug,
        },
        "panels": comparison_labels,
        "note": (
            "The comparison strip uses the strongest trained patch-text alignment prompt. All diagnostic maps are "
            "shown as overlays on the original image for easier spatial comparison. The panel keeps one "
            "reconstruction view (`reconstruction.png`) for compactness."
        ),
    }


def build_probe_outlier_audit(
    *,
    probe_visualization: dict[str, object],
    outlier_token_visualization: dict[str, object],
) -> dict[str, object]:
    """Summarize dominant pooling-readout modes and their overlap with outlier tokens."""
    head_statistics = probe_visualization.get("head_statistics")
    if not isinstance(head_statistics, list):
        return {
            "num_heads": 0,
            "unique_head_peak_count": 0,
            "left_edge_peak_head_count": 0,
            "left_edge_peak_head_fraction": 0.0,
            "outlier_overlap_head_count": 0,
            "outlier_overlap_head_fraction": 0.0,
            "head_peak_histogram": [],
            "dominant_readout_modes": [],
            "outlier_overlap_heads": [],
        }

    top_outlier_patch_coordinates = outlier_token_visualization.get("top_outlier_patch_coordinates")
    if isinstance(top_outlier_patch_coordinates, list):
        outlier_peak_set = {
            (int(item["patch_y"]), int(item["patch_x"]))
            for item in top_outlier_patch_coordinates
            if isinstance(item, dict) and "patch_y" in item and "patch_x" in item
        }
    else:
        outlier_peak_set = set()

    peak_counter: Counter[tuple[int, int]] = Counter()
    peak_to_heads: dict[tuple[int, int], list[int]] = {}
    outlier_overlap_heads: list[dict[str, object]] = []
    left_edge_peak_head_count = 0

    for head_summary in head_statistics:
        if not isinstance(head_summary, dict):
            continue
        top_patches = head_summary.get("top_patches")
        if not isinstance(top_patches, list) or len(top_patches) == 0 or not isinstance(top_patches[0], dict):
            continue
        peak_patch = top_patches[0]
        patch_y = int(peak_patch["patch_y"])
        patch_x = int(peak_patch["patch_x"])
        peak_coordinate = (patch_y, patch_x)
        head_index = int(head_summary["head_index"])
        peak_counter[peak_coordinate] += 1
        peak_to_heads.setdefault(peak_coordinate, []).append(head_index)
        if patch_x == 0:
            left_edge_peak_head_count += 1
        if peak_coordinate in outlier_peak_set:
            outlier_overlap_heads.append(
                {
                    "head_index": head_index,
                    "patch_y": patch_y,
                    "patch_x": patch_x,
                    "max_attention": float(head_summary["max_attention"]),
                }
            )

    num_heads = len(head_statistics)
    head_peak_histogram = [
        {
            "patch_y": patch_y,
            "patch_x": patch_x,
            "count": count,
            "head_indices": sorted(peak_to_heads[(patch_y, patch_x)]),
        }
        for (patch_y, patch_x), count in sorted(
            peak_counter.items(),
            key=lambda item: (-item[1], item[0][0], item[0][1]),
        )
    ]
    outlier_overlap_head_count = len(outlier_overlap_heads)
    return {
        "num_heads": num_heads,
        "unique_head_peak_count": len(peak_counter),
        "left_edge_peak_head_count": left_edge_peak_head_count,
        "left_edge_peak_head_fraction": float(left_edge_peak_head_count / num_heads) if num_heads > 0 else 0.0,
        "outlier_overlap_head_count": outlier_overlap_head_count,
        "outlier_overlap_head_fraction": float(outlier_overlap_head_count / num_heads) if num_heads > 0 else 0.0,
        "head_peak_histogram": head_peak_histogram,
        "dominant_readout_modes": head_peak_histogram[:3],
        "outlier_overlap_heads": outlier_overlap_heads,
    }


def build_metadata(
    *,
    args: argparse.Namespace,
    effective_precision: str,
    device: torch.device,
    preprocess: ImageResizeCropMetadata,
    coords: torch.Tensor,
    patch_grid: torch.Tensor,
    payload: dict[str, object],
    image_feat: torch.Tensor,
    model: Any,
    probe_visualization: dict[str, object],
    outlier_token_visualization: dict[str, object],
    patch_text_alignment_visualization: dict[str, object] | None,
    siglip2_patch_text_alignment_visualization: dict[str, object] | None,
    reconstruction: dict[str, object],
    reconstruction_sensitivity: dict[str, object],
    comparison_panel: dict[str, object] | None,
    self_attention_export: dict[str, object] | None = None,
) -> dict[str, object]:
    """Assemble one JSON-serializable metadata payload for the saved artifacts."""
    attn_chunks = payload.get("attn", [])
    attn_shapes = [list(chunk.shape) for chunk in attn_chunks] if isinstance(attn_chunks, list) else []
    q_tensor = payload.get("q")
    k_tensor = payload.get("k")
    v_tensor = payload.get("v")
    patch_size = list(getattr(model.network, "patch_size", (1, 16, 16)))
    probe_outlier_audit = build_probe_outlier_audit(
        probe_visualization=probe_visualization,
        outlier_token_visualization=outlier_token_visualization,
    )
    metadata = {
        "mode": "pooling_probe_to_patch",
        "config_path": args.config,
        "checkpoint_path": args.checkpoint,
        "image_path": args.image,
        "preprocess_mode": "sparse_eval_exact",
        "device": str(device),
        "precision_requested": args.precision,
        "precision_effective": effective_precision,
        "heatmap_scaling": args.heatmap_scaling,
        "overlay_alpha": args.overlay_alpha,
        "probe_threshold": args.probe_threshold,
        "encoder_dense_train_backend": getattr(model.network.encoder, "dense_train_backend", None),
        "patch_size": patch_size,
        "temporal_repeat_for_patch_size": int(patch_size[0]),
        "sparse_preprocess": {
            "min_resolution": list(_EXACT_SPARSE_MIN_RESOLUTION),
            "max_resolution": list(_EXACT_SPARSE_MAX_RESOLUTION),
            "size_factor": int(_EXACT_SPARSE_SIZE_FACTOR),
            "random_crop": False,
            "random_resolution": False,
            "padding_type": "zero",
            "temporal_padding_to": int(patch_size[0]),
        },
        "num_patch_tokens": int(coords.shape[0]),
        "patch_grid_shape": list(patch_grid.shape),
        "image_feature_shape": list(image_feat.shape),
        "preprocess": asdict(preprocess),
        "probe_payload": {
            "mode": payload.get("mode"),
            "layer_idx": payload.get("layer_idx"),
            "q_seqlen": payload.get("q_seqlen"),
            "kv_seqlen": payload.get("kv_seqlen"),
            "q_shape": list(q_tensor.shape) if isinstance(q_tensor, torch.Tensor) else None,
            "k_shape": list(k_tensor.shape) if isinstance(k_tensor, torch.Tensor) else None,
            "v_shape": list(v_tensor.shape) if isinstance(v_tensor, torch.Tensor) else None,
            "attn_shapes": attn_shapes,
            "i4_attn_backends": payload.get("i4_attn_backends"),
            "sparse_backend": payload.get("sparse_backend"),
            "resolved_attention_backend": payload.get("resolved_attention_backend"),
            "resolved_attention_backend_error": payload.get("resolved_attention_backend_error"),
            "attention_reduction": "mean_over_heads",
        },
        "probe_attention_note": (
            "Probe->patch visualizes the pooling head cross-attention used to pool encoder patches into the image "
            "feature. It is a pooling readout diagnostic, not encoder self-attention, not decoder attention, and "
            "not an object-localization map."
        ),
        "position_encoding_note": (
            "Saved probe Q/K/V are captured at the pooling head. "
            "This path uses cross-attention over encoder patch tokens."
        ),
        "reconstruction": reconstruction,
        "reconstruction_sensitivity": reconstruction_sensitivity,
        "probe_visualization": probe_visualization,
        "outlier_token_visualization": outlier_token_visualization,
        "probe_outlier_audit": probe_outlier_audit,
    }
    if patch_text_alignment_visualization is not None:
        metadata["patch_text_alignment_visualization"] = patch_text_alignment_visualization
    if siglip2_patch_text_alignment_visualization is not None:
        metadata["siglip2_patch_text_alignment_visualization"] = siglip2_patch_text_alignment_visualization
    if comparison_panel is not None:
        metadata["comparison_panel"] = comparison_panel
    if self_attention_export is not None:
        metadata["self_attention_export"] = self_attention_export
    return metadata


def write_bundle_summary(output_dir: Path, metadata: dict[str, object]) -> Path:
    """Write one compact JSON summary for the already-final artifact bundle."""
    selected_filenames = sorted(
        child_path.name
        for child_path in output_dir.iterdir()
        if child_path.is_file() and child_path.name != "summary.json"
    )
    prompt_labels: list[str] = []
    for summary_key in ["patch_text_alignment_visualization", "siglip2_patch_text_alignment_visualization"]:
        prompt_summary = metadata.get(summary_key)
        if not isinstance(prompt_summary, dict):
            continue
        prompt_entries = prompt_summary.get("prompts", [])
        if not isinstance(prompt_entries, list):
            continue
        for entry in prompt_entries:
            if not isinstance(entry, dict):
                continue
            display_label = entry.get("display_label")
            if isinstance(display_label, str) and display_label not in prompt_labels:
                prompt_labels.append(display_label)

    clean_summary = {
        "source_run_dir": str(output_dir),
        "selected_files": selected_filenames,
        "step_notes": [
            "This run directory already contains the compact review bundle only.",
            "Raw debug tensors and deprecated prompt figures are not written by default.",
        ],
        "prompt_labels": prompt_labels,
        "outlier_feature_source": metadata.get("outlier_token_visualization", {}).get("feature_source")
        if isinstance(metadata.get("outlier_token_visualization"), dict)
        else None,
        "probe_outlier_audit": metadata.get("probe_outlier_audit")
        if isinstance(metadata.get("probe_outlier_audit"), dict)
        else None,
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(clean_summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")
    return summary_path


def main() -> None:
    args = parse_args()
    setup_environment(args.user)
    previous_backend_environment = apply_backend_environment_overrides(
        args.i4_attn_backends,
        args.sparse_backend,
    )

    try:
        image_path = Path(args.image)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if (args.query_patch is not None or args.query_pixel is not None) and not args.render_rollout:
            raise ValueError("Query overlays require --render_rollout.")

        device = resolve_device(args.device)
        effective_precision = resolve_effective_precision(args.precision, device)

        from cosmos_framework.evaluation.tokenizer.model_runners import load_uniae_model

        model, _ = load_uniae_model(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            use_ema=args.use_ema,
            precision=effective_precision,
            device=device,
            s3_credential=args.s3_credential,
        )
        if hasattr(model.network, "encoder") and hasattr(model.network.encoder, "dense_train_backend"):
            model.network.encoder.dense_train_backend = "disabled"
        patch_size = tuple(getattr(model.network, "patch_size", (1, 16, 16)))
        if int(patch_size[1]) != int(patch_size[2]):
            raise ValueError(f"Expected square spatial patch size for visualization, got {patch_size}.")

        with Image.open(image_path) as opened_image:
            model_input, original_image, model_input_image, preprocess = prepare_image_for_visualization(
                opened_image,
                patch_size=patch_size,
            )

        original_image.save(output_dir / "original.png")
        model_input_image.save(output_dir / "model_input.png")

        model_dtype = next(model.network.parameters()).dtype
        image_batch = model_input.to(device=device, dtype=model_dtype)  # [1,T,H,W,C]

        input_reconstruction_image, reconstruction_image = reconstruct_image_batch(model, image_batch)
        reconstruction_summary = render_reconstruction_artifacts(
            output_dir,
            input_image=input_reconstruction_image,
            reconstruction_image=reconstruction_image,
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=args.overlay_alpha,
            heatmap_scaling=args.heatmap_scaling,
        )

        coords, payload, image_feat, encoder_hidden = capture_probe_attention_debug(model, image_batch)
        payload = augment_payload_with_resolved_backend(payload)
        reconstruction_sensitivity_result = compute_reconstruction_sensitivity_from_final_features(
            model,
            encoder_hidden,
            coords=coords,
            input_image=input_reconstruction_image,
            baseline_reconstruction_image=reconstruction_image,
        )
        reconstruction_sensitivity_summary = render_reconstruction_sensitivity_artifacts(
            output_dir,
            coords=coords,
            sensitivity_result=reconstruction_sensitivity_result,
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=args.overlay_alpha,
            heatmap_scaling=args.heatmap_scaling,
        )
        attention_values, patch_grid, probe_visualization = render_probe_attention_maps(
            output_dir,
            coords=coords,
            payload=payload,
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=args.overlay_alpha,
            heatmap_scaling=args.heatmap_scaling,
            threshold=args.probe_threshold,
        )
        norm_trace_coords, _, _, _, _, block_outputs = capture_encoder_execution_trace(
            model,
            image_batch,
            enable_debug=False,
            store_attn=False,
        )
        if not torch.equal(norm_trace_coords, coords):
            raise AssertionError("Probe and outlier-token captures must share the same encoder patch coords.")
        outlier_token_visualization = render_outlier_token_analysis(
            output_dir,
            coords=coords,
            final_encoder_features=block_outputs[-1],  # [N,C]
            layer_outputs=block_outputs,
            preprocess=preprocess,
            original_image=original_image,
            overlay_alpha=args.overlay_alpha,
            heatmap_scaling=args.heatmap_scaling,
        )
        patch_text_alignment_visualization: dict[str, object] | None = None
        siglip2_patch_text_alignment_visualization: dict[str, object] | None = None
        comparison_panel: dict[str, object] | None = None
        prompt_specs = build_prompt_embedding_specs(
            model,
            prompt_classes=args.prompt_class,
            prompt_texts=args.prompt_text,
        )
        if prompt_specs:
            patch_text_alignment_results = [
                compute_patch_text_alignment_from_final_features(
                    model,
                    encoder_hidden,
                    coords=coords,
                    prompt_spec=prompt_spec,
                )
                for prompt_spec in prompt_specs
            ]
            patch_text_alignment_visualization = render_patch_text_alignment_maps(
                output_dir,
                coords=coords,
                prompt_results=patch_text_alignment_results,
                preprocess=preprocess,
                original_image=original_image,
                overlay_alpha=args.overlay_alpha,
                heatmap_scaling=args.heatmap_scaling,
                grid_prefix="patch-text-alignment-grid",
                method_description=(
                    "Patch-text alignment map using the pooling head's per-patch alignment transform without "
                    "attention aggregation: value projection, attention output projection, head layernorm, and "
                    "head MLP residual are applied to each patch independently before patch-text cosine."
                ),
                feature_source="pooling_head_per_patch_transform_without_attention_aggregation",
                absolute_threshold=args.patch_text_alignment_absolute_threshold,
            )
            siglip2_patch_text_alignment_results: list[PatchTextAlignmentResult] | None = None
            if args.render_teacher_prompt_baseline:
                teacher_coords, _, teacher_encoder_hidden = capture_teacher_encoder_prompt_baseline(
                    model,
                    image_batch,
                )
                if not torch.equal(teacher_coords, coords):
                    raise AssertionError(
                        "SigLIP2 and trained encoder prompt baselines must share the same patch coords."
                    )
                siglip2_patch_text_alignment_results = [
                    compute_patch_text_alignment_from_pooling_head(
                        model.network.teacher_encoder.head,
                        teacher_encoder_hidden,
                        coords=teacher_coords,
                        prompt_spec=prompt_spec,
                    )
                    for prompt_spec in prompt_specs
                ]
                siglip2_patch_text_alignment_visualization = render_patch_text_alignment_maps(
                    output_dir,
                    coords=teacher_coords,
                    prompt_results=siglip2_patch_text_alignment_results,
                    preprocess=preprocess,
                    original_image=original_image,
                    overlay_alpha=args.overlay_alpha,
                    heatmap_scaling=args.heatmap_scaling,
                    grid_prefix="siglip2-patch-text-alignment-grid",
                    method_description=(
                        "Patch-text alignment map on the frozen internal SigLIP2 baseline using the "
                        "SigLIP2 pooling head's per-patch alignment transform without attention aggregation."
                    ),
                    feature_source="frozen_siglip2_pooling_head_per_patch_transform_without_attention_aggregation",
                    absolute_threshold=args.patch_text_alignment_absolute_threshold,
                )
            selected_prompt_index = select_primary_patch_text_alignment_result(patch_text_alignment_results)
            comparison_panel = render_comparison_panel(
                output_dir,
                coords=coords,
                preprocess=preprocess,
                original_image=original_image,
                patch_text_alignment_result=patch_text_alignment_results[selected_prompt_index],
                siglip2_patch_text_alignment_result=(
                    siglip2_patch_text_alignment_results[selected_prompt_index]
                    if siglip2_patch_text_alignment_results is not None
                    else None
                ),
                reconstruction_sensitivity_result=reconstruction_sensitivity_result,
                overlay_alpha=args.overlay_alpha,
                heatmap_scaling=args.heatmap_scaling,
            )
        query_selection = resolve_rollout_query_selection(
            coords,
            preprocess,
            query_patch=tuple(args.query_patch) if args.query_patch is not None else None,
            query_pixel=tuple(args.query_pixel) if args.query_pixel is not None else None,
        )

        self_attention_export: dict[str, object] | None = None
        if args.export_self_attn:
            self_coords, _, latent_reference, encoder_reference, attention_reference, block_reference = (
                capture_encoder_execution_trace(
                    model,
                    image_batch,
                    enable_debug=False,
                    store_attn=False,
                )
            )
            self_coords_debug, self_layer_payloads, latent_debug, encoder_debug, attention_debug, block_debug = (
                capture_encoder_execution_trace(
                    model,
                    image_batch,
                    enable_debug=True,
                    store_attn=args.self_attn_store_attn,
                )
            )
            if not torch.equal(self_coords, coords) or not torch.equal(self_coords_debug, coords):
                raise AssertionError(
                    "Probe and encoder self-attention captures must share the same encoder patch coords."
                )
            artifact_summaries = save_encoder_self_attention_artifacts(
                output_dir,
                coords,
                self_layer_payloads,
                store_attn=args.self_attn_store_attn,
            )
            attention_output_drift = compute_per_layer_drift_summaries(attention_reference, attention_debug)
            block_output_drift = compute_per_layer_drift_summaries(block_reference, block_debug)
            resolved_backends = [
                payload_summary.get("resolved_attention_backend")
                for payload_summary in artifact_summaries
                if payload_summary.get("resolved_attention_backend") is not None
            ]
            self_attention_export = {
                "enabled": True,
                "store_attn": args.self_attn_store_attn,
                "num_layers": len(self_layer_payloads),
                "artifact_summaries": artifact_summaries,
                "resolved_attention_backends": sorted({str(name) for name in resolved_backends}),
                "drift": build_self_attention_drift_metadata(
                    attention_output_drift=attention_output_drift,
                    block_output_drift=block_output_drift,
                    encoder_post_layernorm_drift=compute_tensor_drift_summary(encoder_reference, encoder_debug),
                    latent_drift=compute_tensor_drift_summary(latent_reference, latent_debug),
                ),
                "position_encoding_note": (
                    "Learned 2D PE is applied once at encoder input; RoPE is applied per block to Q/K. "
                    "Saved Q/K therefore already contain both effects."
                ),
            }
            if args.render_rollout:
                if not args.self_attn_store_attn:
                    raise ValueError("--render_rollout requires saved attention weights; pass --self_attn_store_attn.")
                rollout_summary = render_saved_self_attention_rollout(
                    output_dir,
                    coords=coords,
                    preprocess=preprocess,
                    original_image=original_image,
                    overlay_alpha=args.overlay_alpha,
                    query_selection=query_selection,
                )
                self_attention_export["rollout"] = rollout_summary
        elif args.render_rollout:
            rollout_summary = render_saved_self_attention_rollout(
                output_dir,
                coords=coords,
                preprocess=preprocess,
                original_image=original_image,
                overlay_alpha=args.overlay_alpha,
                heatmap_scaling=args.heatmap_scaling,
                query_selection=query_selection,
            )
            self_attention_export = {
                "enabled": False,
                "store_attn": False,
                "num_layers": rollout_summary["num_layers"],
                "resolved_attention_backends": [],
                "rollout": rollout_summary,
            }

        metadata = build_metadata(
            args=args,
            effective_precision=effective_precision,
            device=device,
            preprocess=preprocess,
            coords=coords,
            patch_grid=patch_grid,
            payload=payload,
            image_feat=image_feat,
            model=model,
            probe_visualization=probe_visualization,
            outlier_token_visualization=outlier_token_visualization,
            patch_text_alignment_visualization=patch_text_alignment_visualization,
            siglip2_patch_text_alignment_visualization=siglip2_patch_text_alignment_visualization,
            reconstruction=reconstruction_summary,
            reconstruction_sensitivity=reconstruction_sensitivity_summary,
            comparison_panel=comparison_panel,
            self_attention_export=self_attention_export,
        )
        with (output_dir / "metadata.json").open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2, sort_keys=True)
            metadata_file.write("\n")
        summary_path = write_bundle_summary(output_dir, metadata)

        logging.info("Saved attention-visualization artifacts to {}", output_dir)
        logging.info("Saved bundle summary to {}", summary_path)
    finally:
        restore_backend_environment(previous_backend_environment)


if __name__ == "__main__":
    main()

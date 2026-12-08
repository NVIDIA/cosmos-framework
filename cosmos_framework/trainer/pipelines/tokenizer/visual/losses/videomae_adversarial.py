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

"""VideoMAE feature adversary for decoder-only UniAE reconstruction tuning.

Reconstruction samples may have different native resolutions and temporal
windows, pixels arrive in ``[-1, 1]``, and the module is owned by
:class:`TokenizerModel` so trainable heads and LeCam state participate in exact
checkpoints.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import attrs
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

VIDEOMAE_IMAGE_MEAN = (0.485, 0.456, 0.406)
VIDEOMAE_IMAGE_STD = (0.229, 0.224, 0.225)


@attrs.define(slots=False)
class VideoMAEAdversarialConfig:
    """Configuration for the decoder-only VideoMAE adversarial objective."""

    enabled: bool = False
    checkpoint_path: str = ""
    checkpoint_sha256: str = ""
    task_pattern: str = r"video_rec"
    start_iteration: int = 0
    ramp_iterations: int = 0
    update_interval: int = 5
    generator_weight: float = 0.3
    discriminator_weight: float = 0.3
    discriminator_lr: float = 2.0e-5
    discriminator_betas: tuple[float, float] = (0.9, 0.95)
    discriminator_weight_decay: float = 1.0e-4
    num_frames: int = 16
    temporal_views: tuple[str, ...] = ("global",)
    preprocess_size: int = 224
    spatial_view_source: str = "shared_256"
    shared_crop_size: int = 256
    feature_taps: tuple[int, ...] = (2, 5, 8, 11)
    head_kernel_size: int = 9
    local_batch_size: int = 8
    norm_eps: float = 1.0e-6
    spectral_norm: bool = True
    diff_augment_probability: float = 1.0
    diff_augment_cutout_ratio: float = 0.2
    lecam_enabled: bool = True
    lecam_weight: float = 1.0e-3
    lecam_decay: float = 0.999


def uniform_temporal_indices(num_frames: int, num_samples: int, *, device: torch.device) -> torch.Tensor:
    """Return centered uniform indices, repeating evenly for short clips."""
    if num_frames <= 0 or num_samples <= 0:
        raise ValueError(f"Frame and sample counts must be positive, got {num_frames} and {num_samples}.")
    offsets = (torch.arange(num_samples, device=device, dtype=torch.float64) + 0.5) * num_frames / num_samples  # [S]
    return offsets.floor().to(torch.long).clamp_max(num_frames - 1)  # [S]


def local_temporal_indices(
    num_frames: int,
    num_samples: int,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:  # returns [S]
    """Return a random contiguous view, repeating evenly when the clip is short."""
    if num_frames <= 0 or num_samples <= 0:
        raise ValueError(f"Frame and sample counts must be positive, got {num_frames} and {num_samples}.")
    if num_frames <= num_samples:
        return uniform_temporal_indices(num_frames, num_samples, device=device)  # [S]
    start = torch.randint(
        num_frames - num_samples + 1,
        (),
        device=device,
        generator=generator,
    )  # []
    offsets = torch.arange(num_samples, device=device)  # [S]
    return start + offsets  # [S]


def native_square_crop_from_shared_position(
    video: torch.Tensor,
    *,
    shared_crop_position: tuple[int, int],
    shared_crop_size: int,
) -> torch.Tensor:  # returns [T,3,S,S]
    """Map a shared resized-crop position to one native square crop.

    ``resize_and_crop`` first scales the short edge to ``shared_crop_size``
    and then samples an offset on the long edge. Mapping that offset by its
    normalized extent recovers the same spatial region before interpolation,
    up to integer rounding at the native pixel grid.
    """
    if video.ndim != 4 or video.shape[1] != 3:
        raise ValueError(f"UniAE video must have shape [T,3,H,W], got {tuple(video.shape)}.")
    if shared_crop_size <= 0:
        raise ValueError(f"Shared crop size must be positive, got {shared_crop_size}.")
    height, width = int(video.shape[2]), int(video.shape[3])
    if height <= 0 or width <= 0:
        raise ValueError(f"Video spatial dimensions must be positive, got {(height, width)}.")

    scale = max(shared_crop_size / height, shared_crop_size / width)
    resized_height = int(height * scale)
    resized_width = int(width * scale)
    if resized_height < shared_crop_size or resized_width < shared_crop_size:
        scale_fix = max(shared_crop_size / resized_height, shared_crop_size / resized_width)
        resized_height = int(resized_height * scale_fix)
        resized_width = int(resized_width * scale_fix)

    shared_start_y, shared_start_x = shared_crop_position
    shared_extent_y = max(0, resized_height - shared_crop_size)
    shared_extent_x = max(0, resized_width - shared_crop_size)
    native_side = min(height, width)
    native_extent_y = height - native_side
    native_extent_x = width - native_side

    clipped_shared_y = min(max(int(shared_start_y), 0), shared_extent_y)
    clipped_shared_x = min(max(int(shared_start_x), 0), shared_extent_x)
    normalized_y = clipped_shared_y / shared_extent_y if shared_extent_y > 0 else 0.0
    normalized_x = clipped_shared_x / shared_extent_x if shared_extent_x > 0 else 0.0
    native_start_y = round(normalized_y * native_extent_y)
    native_start_x = round(normalized_x * native_extent_x)
    return video[
        :,
        :,
        native_start_y : native_start_y + native_side,
        native_start_x : native_start_x + native_side,
    ]  # [T,3,S,S]


def _read_legacy_state(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    """Read an InternVideo VideoMAE checkpoint and unwrap its tensor state."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"VideoMAE discriminator checkpoint does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except (RuntimeError, TypeError):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError(f"VideoMAE checkpoint must contain a mapping: {path}")
    for container_key in ("model", "module"):
        candidate = payload.get(container_key)
        if isinstance(candidate, Mapping):
            payload = candidate
            break
    tensor_state = {str(key): value for key, value in payload.items() if isinstance(value, torch.Tensor)}
    if len(tensor_state) != len(payload):
        raise TypeError(f"VideoMAE checkpoint contains non-tensor state: {path}")
    return tensor_state


def _sha256_file(path: Path, chunk_size: int = 32 * 1024 * 1024) -> str:
    """Return the digest of one local immutable initialization checkpoint."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _legacy_direct_key(target_key: str) -> str | None:
    """Map a non-QKV Transformers VideoMAE key to the legacy checkpoint."""
    patch_prefix = "embeddings.patch_embeddings.projection."
    if target_key.startswith(patch_prefix):
        return "encoder.patch_embed.proj." + target_key.removeprefix(patch_prefix)
    layer_prefix = "encoder.layer."
    if not target_key.startswith(layer_prefix):
        return None
    layer_text, separator, suffix = target_key.removeprefix(layer_prefix).partition(".")
    if not separator or not layer_text.isdigit():
        return None
    suffixes = {
        "attention.output.dense.weight": "attn.proj.weight",
        "attention.output.dense.bias": "attn.proj.bias",
        "intermediate.dense.weight": "mlp.fc1.weight",
        "intermediate.dense.bias": "mlp.fc1.bias",
        "output.dense.weight": "mlp.fc2.weight",
        "output.dense.bias": "mlp.fc2.bias",
        "layernorm_before.weight": "norm1.weight",
        "layernorm_before.bias": "norm1.bias",
        "layernorm_after.weight": "norm2.weight",
        "layernorm_after.bias": "norm2.bias",
    }
    legacy_suffix = suffixes.get(suffix)
    return f"encoder.blocks.{int(layer_text)}.{legacy_suffix}" if legacy_suffix is not None else None


def convert_legacy_videomae_state(
    legacy_state: Mapping[str, torch.Tensor],
    destination_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert the published InternVideo VideoMAE-B encoder into HF layout."""
    converted: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    split_qkv: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get_source(key: str) -> torch.Tensor:
        if key not in legacy_state:
            raise KeyError(f"VideoMAE checkpoint is missing required key {key!r}.")
        consumed.add(key)
        return legacy_state[key]

    def get_qkv(layer_index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = split_qkv.get(layer_index)
        if cached is not None:
            return cached
        combined = get_source(f"encoder.blocks.{layer_index}.attn.qkv.weight")  # [3D,D]
        if combined.ndim != 2 or combined.shape[0] % 3 != 0:
            raise ValueError(f"Invalid VideoMAE QKV shape at block {layer_index}: {tuple(combined.shape)}")
        cached = combined.chunk(3, dim=0)  # three [D,D]
        split_qkv[layer_index] = cached
        return cached

    attention_marker = ".attention.attention."
    for target_key, target_tensor in destination_state.items():
        source_tensor: torch.Tensor | None = None
        if target_key.startswith("encoder.layer.") and attention_marker in target_key:
            layer_text, _marker, suffix = target_key.removeprefix("encoder.layer.").partition(attention_marker)
            projection_name, separator, parameter_kind = suffix.partition(".")
            if layer_text.isdigit() and separator and projection_name in {"query", "key", "value"}:
                layer_index = int(layer_text)
                if parameter_kind == "weight":
                    projection_index = {"query": 0, "key": 1, "value": 2}[projection_name]
                    source_tensor = get_qkv(layer_index)[projection_index]  # [D,D]
                elif parameter_kind == "bias":
                    if projection_name == "key":
                        source_tensor = torch.zeros_like(target_tensor)  # [D]
                    else:
                        bias_name = "q_bias" if projection_name == "query" else "v_bias"
                        source_tensor = get_source(f"encoder.blocks.{layer_index}.attn.{bias_name}")  # [D]
        if source_tensor is None:
            source_key = _legacy_direct_key(target_key)
            if source_key is None:
                raise KeyError(f"Unsupported VideoMAE destination key {target_key!r}.")
            source_tensor = get_source(source_key)
        if source_tensor.shape != target_tensor.shape:
            raise ValueError(
                f"VideoMAE shape mismatch for {target_key}: source={tuple(source_tensor.shape)}, "
                f"destination={tuple(target_tensor.shape)}"
            )
        converted[target_key] = source_tensor

    allowed_unused = {"encoder.norm.weight", "encoder.norm.bias"}
    unexpected = sorted(
        key for key in legacy_state if key.startswith("encoder.") and key not in consumed and key not in allowed_unused
    )
    if unexpected:
        raise ValueError(f"VideoMAE checkpoint has unmapped encoder keys: {unexpected[:20]}")
    return converted


def _normalize_transformers_videomae_state(
    source_state: Mapping[str, torch.Tensor],
    destination_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Bridge the older per-projection bias layout to current Transformers."""
    normalized: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    for destination_key, destination_tensor in destination_state.items():
        source_key = destination_key
        if destination_key.endswith(".attention.attention.q_bias"):
            source_key = destination_key.removesuffix("q_bias") + "query.bias"
        elif destination_key.endswith(".attention.attention.v_bias"):
            source_key = destination_key.removesuffix("v_bias") + "value.bias"
        if source_key not in source_state:
            raise KeyError(f"Materialized VideoMAE state is missing {source_key!r}.")
        source_tensor = source_state[source_key]
        if source_tensor.shape != destination_tensor.shape:
            raise ValueError(
                f"Materialized VideoMAE shape mismatch for {destination_key}: "
                f"source={tuple(source_tensor.shape)}, destination={tuple(destination_tensor.shape)}"
            )
        normalized[destination_key] = source_tensor
        consumed.add(source_key)

    allowed_unused = {key for key in source_state if key.endswith(".attention.attention.key.bias")}
    unexpected = sorted(set(source_state) - consumed - allowed_unused)
    if unexpected:
        raise ValueError(f"Materialized VideoMAE state has unexpected tensors: {unexpected[:20]}")
    return normalized


def load_legacy_videomae_backbone(checkpoint_path: str | Path) -> nn.Module:
    """Construct VideoMAE-B/16x2 and strictly load legacy or HF-layout weights."""
    from transformers import VideoMAEConfig, VideoMAEModel

    config = VideoMAEConfig(
        image_size=224,
        patch_size=16,
        num_channels=3,
        num_frames=16,
        tubelet_size=2,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        layer_norm_eps=1.0e-6,
        qkv_bias=True,
        use_mean_pooling=True,
    )
    backbone = VideoMAEModel(config)  # module
    source_state = _read_legacy_state(checkpoint_path)
    destination_state = backbone.state_dict()
    if set(source_state) == set(destination_state):
        resolved_state = dict(source_state)
    elif "embeddings.patch_embeddings.projection.weight" in source_state:
        resolved_state = _normalize_transformers_videomae_state(source_state, destination_state)
    else:
        resolved_state = convert_legacy_videomae_state(source_state, destination_state)
    load_result = backbone.load_state_dict(resolved_state, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            f"Strict VideoMAE load failed: missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
        )
    return backbone


class TemporallyConsistentDiffAugment(nn.Module):
    """Apply translation, color, and cutout with one transform per video."""

    def __init__(self, probability: float, cutout_ratio: float) -> None:
        super().__init__()
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"DiffAug probability must be in [0,1], got {probability}.")
        if not 0.0 <= cutout_ratio <= 1.0:
            raise ValueError(f"DiffAug cutout ratio must be in [0,1], got {cutout_ratio}.")
        self.probability: float = float(probability)
        self.cutout_ratio: float = float(cutout_ratio)

    @staticmethod
    def _translate(video: torch.Tensor) -> torch.Tensor:
        batch, _channels, _time, height, width = video.shape
        max_y = round(height * 0.125)
        max_x = round(width * 0.125)
        shifts_y = torch.randint(-max_y, max_y + 1, (batch,), device=video.device)  # [B]
        shifts_x = torch.randint(-max_x, max_x + 1, (batch,), device=video.device)  # [B]
        padded = F.pad(video, (1, 1, 1, 1))  # [B,C,T,H+2,W+2]
        outputs: list[torch.Tensor] = []
        for batch_index in range(batch):
            y_indices = (torch.arange(height, device=video.device) + shifts_y[batch_index] + 1).clamp(
                0, height + 1
            )  # [H]
            x_indices = (torch.arange(width, device=video.device) + shifts_x[batch_index] + 1).clamp(
                0, width + 1
            )  # [W]
            translated = padded[batch_index].index_select(-2, y_indices).index_select(-1, x_indices)  # [C,T,H,W]
            outputs.append(translated)
        return torch.stack(outputs, dim=0)  # [B,C,T,H,W]

    @staticmethod
    def _color(video: torch.Tensor) -> torch.Tensor:
        batch = video.shape[0]
        random = torch.rand((3, batch, 1, 1, 1), device=video.device, dtype=video.dtype)  # [3,B,1,1,1]
        video = video + random[0].unsqueeze(-1) - 0.5  # [B,C,T,H,W]
        channel_mean = video.mean(dim=1, keepdim=True)  # [B,1,T,H,W]
        video = (video - channel_mean) * (random[1].unsqueeze(-1) * 2.0) + channel_mean  # [B,C,T,H,W]
        global_mean = video.mean(dim=(1, 2, 3, 4), keepdim=True)  # [B,1,1,1,1]
        return (video - global_mean) * (random[2].unsqueeze(-1) + 0.5) + global_mean  # [B,C,T,H,W]

    def _cutout(self, video: torch.Tensor) -> torch.Tensor:
        batch, _channels, _time, height, width = video.shape
        cutout_height = round(height * self.cutout_ratio)
        cutout_width = round(width * self.cutout_ratio)
        if cutout_height <= 0 or cutout_width <= 0:
            return video
        mask = torch.ones((batch, 1, 1, height, width), device=video.device, dtype=video.dtype)  # [B,1,1,H,W]
        centers_y = torch.randint(0, height, (batch,), device=video.device)  # [B]
        centers_x = torch.randint(0, width, (batch,), device=video.device)  # [B]
        for batch_index in range(batch):
            start_y = max(0, int(centers_y[batch_index].item()) - cutout_height // 2)
            start_x = max(0, int(centers_x[batch_index].item()) - cutout_width // 2)
            end_y = min(height, start_y + cutout_height)
            end_x = min(width, start_x + cutout_width)
            mask[batch_index, :, :, start_y:end_y, start_x:end_x] = 0.0  # [1,1,h,w]
        return video * mask  # [B,C,T,H,W]

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """Apply independently enabled transforms to ``[B,C,T,H,W]`` input."""
        if self.probability == 0.0:
            return video
        choices = torch.rand((3,), device=video.device) < self.probability  # [3]
        video = video.float()  # [B,C,T,H,W]
        if bool(choices[0]):
            video = self._translate(video)  # [B,C,T,H,W]
        if bool(choices[1]):
            video = self._color(video)  # [B,C,T,H,W]
        if bool(choices[2]):
            video = self._cutout(video)  # [B,C,T,H,W]
        return video


class LocalBatchNorm1d(nn.Module):
    """Normalize local virtual batches across samples and feature tokens."""

    def __init__(self, channels: int, virtual_batch_size: int = 8, eps: float = 1.0e-6) -> None:
        super().__init__()
        if virtual_batch_size <= 0:
            raise ValueError("virtual_batch_size must be positive.")
        self.virtual_batch_size: int = virtual_batch_size
        self.eps: float = eps
        self.weight: nn.Parameter = nn.Parameter(torch.ones(channels))  # [C]
        self.bias: nn.Parameter = nn.Parameter(torch.zeros(channels))  # [C]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize input shaped ``[B,C,N]`` in at-most-eight sample groups."""
        normalized_groups: list[torch.Tensor] = []
        for group in features.float().split(self.virtual_batch_size, dim=0):
            mean = group.mean(dim=(0, 2), keepdim=True)  # [1,C,1]
            variance = group.var(dim=(0, 2), keepdim=True, unbiased=False)  # [1,C,1]
            normalized = (group - mean) * torch.rsqrt(variance + self.eps)  # [b,C,N]
            normalized = normalized * self.weight[None, :, None] + self.bias[None, :, None]  # [b,C,N]
            normalized_groups.append(normalized)
        return torch.cat(normalized_groups, dim=0)  # [B,C,N]


class SpectralConv1d(nn.Conv1d):
    """Conv1d with the reference one-step spectral-normalization update."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        spectral_norm(self, name="weight", n_power_iterations=1, dim=0, eps=1.0e-12)


class ResidualTemporalBlock(nn.Module):
    """Variance-preserving residual wrapper for one temporal head block."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.block: nn.Module = block

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return (features + self.block(features)) * (1.0 / math.sqrt(2.0))  # [B,C,N]


def _head_block(
    channels: int,
    kernel_size: int,
    *,
    local_batch_size: int,
    norm_eps: float,
    use_spectral_norm: bool,
) -> nn.Sequential:
    convolution = SpectralConv1d if use_spectral_norm else nn.Conv1d
    return nn.Sequential(
        convolution(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode="circular",
        ),
        LocalBatchNorm1d(channels, virtual_batch_size=local_batch_size, eps=norm_eps),
        nn.LeakyReLU(negative_slope=0.2, inplace=True),
    )


def _discriminator_head(
    channels: int,
    *,
    kernel_size: int,
    local_batch_size: int,
    norm_eps: float,
    use_spectral_norm: bool,
) -> nn.Sequential:
    convolution = SpectralConv1d if use_spectral_norm else nn.Conv1d
    return nn.Sequential(
        _head_block(
            channels,
            1,
            local_batch_size=local_batch_size,
            norm_eps=norm_eps,
            use_spectral_norm=use_spectral_norm,
        ),
        ResidualTemporalBlock(
            _head_block(
                channels,
                kernel_size,
                local_batch_size=local_batch_size,
                norm_eps=norm_eps,
                use_spectral_norm=use_spectral_norm,
            )
        ),
        convolution(channels, 1, kernel_size=1),
    )


class VideoMAEFeatureDiscriminator(nn.Module):
    """Frozen VideoMAE features followed by trainable multi-depth temporal heads."""

    def __init__(
        self,
        checkpoint_path: str | Path | None,
        *,
        backbone: nn.Module | None = None,
        hidden_size: int | None = None,
        feature_taps: Sequence[int] = (2, 5, 8, 11),
        preprocess_size: int = 224,
        head_kernel_size: int = 9,
        local_batch_size: int = 8,
        norm_eps: float = 1.0e-6,
        use_spectral_norm: bool = True,
        diff_augment_probability: float = 1.0,
        diff_augment_cutout_ratio: float = 0.2,
    ) -> None:
        super().__init__()
        if backbone is None:
            if checkpoint_path is None:
                raise ValueError("A local VideoMAE checkpoint is required when no test backbone is supplied.")
            backbone = load_legacy_videomae_backbone(checkpoint_path)
        backbone_config = getattr(backbone, "config", None)
        resolved_hidden_size = int(hidden_size or getattr(backbone_config, "hidden_size", 0))
        if resolved_hidden_size <= 0:
            raise ValueError("VideoMAE hidden size must be positive.")
        taps = tuple(int(tap) for tap in feature_taps)
        if not taps or taps != tuple(sorted(set(taps))) or taps[0] < 0:
            raise ValueError(f"Feature taps must be unique increasing block indices, got {taps}.")
        if head_kernel_size <= 0 or head_kernel_size % 2 == 0:
            raise ValueError("VideoMAE head kernel size must be a positive odd integer.")
        if preprocess_size <= 0:
            raise ValueError("VideoMAE preprocess size must be positive.")
        self.backbone: nn.Module = backbone.requires_grad_(False).eval()
        self.feature_taps: tuple[int, ...] = taps
        self.preprocess_size: int = preprocess_size
        self.diff_augment: TemporallyConsistentDiffAugment = TemporallyConsistentDiffAugment(
            probability=diff_augment_probability,
            cutout_ratio=diff_augment_cutout_ratio,
        )
        self.register_buffer(
            "image_mean",
            torch.tensor(VIDEOMAE_IMAGE_MEAN, dtype=torch.float32).view(1, 1, 3, 1, 1),  # [1,1,3,1,1]
        )
        self.register_buffer(
            "image_std",
            torch.tensor(VIDEOMAE_IMAGE_STD, dtype=torch.float32).view(1, 1, 3, 1, 1),  # [1,1,3,1,1]
        )
        self.heads: nn.ModuleList = nn.ModuleList(
            _discriminator_head(
                resolved_hidden_size,
                kernel_size=head_kernel_size,
                local_batch_size=local_batch_size,
                norm_eps=norm_eps,
                use_spectral_norm=use_spectral_norm,
            )
            for _head_index in range(len(taps) + 1)
        )

    def train(self, mode: bool = True) -> VideoMAEFeatureDiscriminator:
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """Return patch logits for native-resolution ``[B,T,3,H,W]`` input."""
        if video.ndim != 5 or video.shape[2] != 3:
            raise ValueError(f"VideoMAE adversary expects [B,T,3,H,W], got {tuple(video.shape)}.")
        augmented = self.diff_augment(video.permute(0, 2, 1, 3, 4) - 0.5)  # [B,3,T,H,W]
        augmented = augmented.permute(0, 2, 1, 3, 4) + 0.5  # [B,T,3,H,W]
        batch, time, channels, height, width = augmented.shape
        if (height, width) != (self.preprocess_size, self.preprocess_size):
            frames = augmented.reshape(batch * time, channels, height, width)  # [B*T,3,H,W]
            frames = F.interpolate(
                frames,
                size=(self.preprocess_size, self.preprocess_size),
                mode="bicubic",
                align_corners=False,
            )  # [B*T,3,R,R]
            augmented = frames.reshape(batch, time, channels, self.preprocess_size, self.preprocess_size)  # [B,T,3,R,R]
        mean = self.image_mean.to(device=augmented.device, dtype=augmented.dtype)  # [1,1,3,1,1]
        std = self.image_std.to(device=augmented.device, dtype=augmented.dtype)  # [1,1,3,1,1]
        normalized = (augmented - mean) / std  # [B,T,3,R,R]
        output = self.backbone(  # hidden states: tuple[[B,N,D]]
            pixel_values=normalized,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = output.hidden_states
        if hidden_states is None or len(hidden_states) == 0:
            raise RuntimeError("VideoMAE backbone did not return hidden states.")
        activations = [hidden_states[0]]  # list[[B,N,D]]
        for tap in self.feature_taps:
            if tap + 1 >= len(hidden_states):
                raise ValueError(f"VideoMAE feature tap {tap} exceeds the backbone depth.")
            activations.append(hidden_states[tap + 1])
        batch = int(video.shape[0])
        head_logits = [
            head(activation.transpose(1, 2)).reshape(batch, -1)  # [B,N]
            for head, activation in zip(self.heads, activations, strict=True)
        ]
        return torch.cat(head_logits, dim=1)  # [B,L]


class UniAEVideoMAEAdversary(nn.Module):
    """Checkpointable UniAE adapter around the VideoMAE discriminator recipe."""

    def __init__(
        self,
        config: VideoMAEAdversarialConfig,
        *,
        backbone: nn.Module | None = None,
        hidden_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config: VideoMAEAdversarialConfig = config
        self._validate_config()
        if backbone is None and config.checkpoint_sha256:
            checkpoint_path = Path(config.checkpoint_path)
            actual_checkpoint_sha256 = _sha256_file(checkpoint_path)
            if actual_checkpoint_sha256 != config.checkpoint_sha256:
                raise ValueError(
                    f"VideoMAE checkpoint SHA-256 mismatch for {checkpoint_path}: expected "
                    f"{config.checkpoint_sha256}, got {actual_checkpoint_sha256}."
                )
        self.discriminator: VideoMAEFeatureDiscriminator = VideoMAEFeatureDiscriminator(
            config.checkpoint_path or None,
            backbone=backbone,
            hidden_size=hidden_size,
            feature_taps=config.feature_taps,
            preprocess_size=config.preprocess_size,
            head_kernel_size=config.head_kernel_size,
            local_batch_size=config.local_batch_size,
            norm_eps=config.norm_eps,
            use_spectral_norm=config.spectral_norm,
            diff_augment_probability=config.diff_augment_probability,
            diff_augment_cutout_ratio=config.diff_augment_cutout_ratio,
        )
        self.register_buffer("lecam_real_ema", torch.zeros((), dtype=torch.float64))  # []
        self.register_buffer("lecam_fake_ema", torch.zeros((), dtype=torch.float64))  # []
        self.register_buffer("lecam_updates", torch.zeros((), dtype=torch.int64))  # []

    def _validate_config(self) -> None:
        config = self.config
        if config.start_iteration < 0 or config.ramp_iterations < 0:
            raise ValueError("Adversarial start and ramp iterations must be nonnegative.")
        if config.update_interval <= 0:
            raise ValueError("Adversarial update_interval must be positive.")
        if config.generator_weight < 0.0 or config.discriminator_weight < 0.0:
            raise ValueError("Adversarial loss weights must be nonnegative.")
        if config.discriminator_lr <= 0.0:
            raise ValueError("Adversarial discriminator learning rate must be positive.")
        if config.checkpoint_sha256 and (
            len(config.checkpoint_sha256) != 64
            or any(character not in "0123456789abcdef" for character in config.checkpoint_sha256)
        ):
            raise ValueError("VideoMAE checkpoint_sha256 must be 64 lowercase hexadecimal characters.")
        if config.num_frames <= 0 or config.preprocess_size <= 0:
            raise ValueError("Adversarial frame count and preprocess size must be positive.")
        if config.shared_crop_size <= 0:
            raise ValueError("VideoMAE shared_crop_size must be positive.")
        if config.spatial_view_source not in {"shared_256", "native_direct"}:
            raise ValueError(
                "VideoMAE spatial_view_source must be 'shared_256' or 'native_direct', "
                f"got {config.spatial_view_source!r}."
            )
        temporal_views = tuple(config.temporal_views)
        if not temporal_views:
            raise ValueError("VideoMAE temporal_views must contain at least one view.")
        if len(set(temporal_views)) != len(temporal_views):
            raise ValueError(f"VideoMAE temporal_views must be unique, got {temporal_views}.")
        unsupported_views = set(temporal_views) - {"global", "local"}
        if unsupported_views:
            raise ValueError(f"Unsupported VideoMAE temporal views: {sorted(unsupported_views)}.")
        if not 0.0 <= config.lecam_decay < 1.0 or config.lecam_weight < 0.0:
            raise ValueError("LeCam decay must be in [0,1) and its weight must be nonnegative.")

    def trainable_head_parameters(self) -> list[nn.Parameter]:
        """Return only the discriminator parameters updated by AdamW."""
        return [parameter for parameter in self.discriminator.heads.parameters() if parameter.requires_grad]

    def weight_ramp(self, iteration: int) -> float:
        """Return the adversarial weight multiplier for one optimizer window."""
        if iteration < self.config.start_iteration:
            return 0.0
        if self.config.ramp_iterations == 0:
            return 1.0
        completed = iteration - self.config.start_iteration + 1
        return min(1.0, completed / self.config.ramp_iterations)

    def should_update_discriminator(self, iteration: int) -> bool:
        """Return whether this optimizer window owns a discriminator update."""
        return self.weight_ramp(iteration) > 0.0 and iteration % self.config.update_interval == 0

    def prepare_paired_batches(
        self,
        real_videos: list[torch.Tensor],  # list[[T,3,H,W]]
        fake_videos: list[torch.Tensor],  # list[[T,3,H,W]]
        *,
        shared_crop_positions: Sequence[tuple[int, int]] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # returns two [V*B,S,3,H,W]
        """Build paired global/local VideoMAE views from UniAE ``[-1,1]`` clips.

        The global view uses centered uniform bins across native time. The
        local view uses one random contiguous window, or the same even frame
        repetition as the global view when a clip is shorter than VideoMAE's
        input. Each temporal index set is sampled once and applied to both the
        real and reconstructed clip. ``shared_256`` consumes the existing
        reconstruction crop unchanged. ``native_direct`` maps that crop's
        normalized position back to a paired native square before VideoMAE's
        single resize. Views are stacked in configured view-major order, so
        averaging the batch keeps the configured GAN weights unchanged. Only
        this frozen discriminator view changes; the reconstruction encoder,
        decoder, losses, and visualization retain native time and space.
        """
        if not real_videos or len(real_videos) != len(fake_videos):
            raise ValueError(
                "VideoMAE adversarial loss requires equally sized nonempty real/fake video lists, "
                f"got {len(real_videos)} and {len(fake_videos)}."
            )
        paired_videos = list(zip(real_videos, fake_videos, strict=True))
        if self.config.spatial_view_source == "native_direct":
            if shared_crop_positions is None or len(shared_crop_positions) != len(paired_videos):
                num_positions = 0 if shared_crop_positions is None else len(shared_crop_positions)
                raise ValueError(
                    "Native-direct VideoMAE views require one shared crop position per real/fake pair, "
                    f"got {num_positions} positions for {len(paired_videos)} pairs."
                )
            native_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for (real_video, fake_video), crop_position in zip(
                paired_videos,
                shared_crop_positions,
                strict=True,
            ):
                if real_video.shape != fake_video.shape:
                    raise ValueError(
                        "VideoMAE real/fake pairs must have identical native shapes, "
                        f"got {tuple(real_video.shape)} and {tuple(fake_video.shape)}."
                    )
                native_pairs.append(
                    (
                        native_square_crop_from_shared_position(
                            real_video,
                            shared_crop_position=crop_position,
                            shared_crop_size=self.config.shared_crop_size,
                        ),
                        native_square_crop_from_shared_position(
                            fake_video,
                            shared_crop_position=crop_position,
                            shared_crop_size=self.config.shared_crop_size,
                        ),
                    )
                )
            paired_videos = native_pairs
        expected_spatial_shape: tuple[int, int] | None = None
        for real_video, fake_video in paired_videos:
            if real_video.ndim != 4 or real_video.shape[1] != 3:
                raise ValueError(f"UniAE real video must have shape [T,3,H,W], got {tuple(real_video.shape)}.")
            if fake_video.ndim != 4 or fake_video.shape[1] != 3:
                raise ValueError(f"UniAE fake video must have shape [T,3,H,W], got {tuple(fake_video.shape)}.")
            if real_video.shape != fake_video.shape:
                raise ValueError(
                    "VideoMAE real/fake pairs must have identical native shapes, "
                    f"got {tuple(real_video.shape)} and {tuple(fake_video.shape)}."
                )
            spatial_shape = (int(real_video.shape[2]), int(real_video.shape[3]))
            if expected_spatial_shape is None:
                expected_spatial_shape = spatial_shape
            elif self.config.spatial_view_source == "shared_256" and spatial_shape != expected_spatial_shape:
                raise ValueError(
                    "VideoMAE adversarial batches require one prepared spatial shape; "
                    f"expected {expected_spatial_shape}, got {spatial_shape}."
                )

        prepared_real: list[torch.Tensor] = []
        prepared_fake: list[torch.Tensor] = []
        for temporal_view in self.config.temporal_views:
            for real_video, fake_video in paired_videos:
                if temporal_view == "global":
                    indices = uniform_temporal_indices(
                        int(real_video.shape[0]),
                        self.config.num_frames,
                        device=real_video.device,
                    )  # [S]
                else:
                    indices = local_temporal_indices(
                        int(real_video.shape[0]),
                        self.config.num_frames,
                        device=real_video.device,
                        generator=generator,
                    )  # [S]
                real_sampled = real_video.index_select(0, indices)  # [S,3,H,W]
                fake_sampled = fake_video.index_select(0, indices)  # [S,3,H,W]
                real_normalized = (real_sampled.float() + 1.0) * 0.5  # [S,3,H,W]
                fake_normalized = (fake_sampled.float() + 1.0) * 0.5  # [S,3,H,W]
                if self.config.spatial_view_source == "native_direct":
                    output_size = (self.config.preprocess_size, self.config.preprocess_size)
                    real_normalized = F.interpolate(
                        real_normalized.clamp(0.0, 1.0),
                        size=output_size,
                        mode="bicubic",
                        align_corners=False,
                    )  # [S,3,R,R]
                    fake_normalized = F.interpolate(
                        fake_normalized.clamp(0.0, 1.0),
                        size=output_size,
                        mode="bicubic",
                        align_corners=False,
                    )  # [S,3,R,R]
                    prepared_real.append(real_normalized)  # [S,3,R,R]
                    prepared_fake.append(fake_normalized)  # [S,3,R,R]
                else:
                    prepared_real.append(real_normalized.clamp(0.0, 1.0))  # [S,3,H,W]
                    prepared_fake.append(fake_normalized.clamp(0.0, 1.0))  # [S,3,H,W]
        return torch.stack(prepared_real, dim=0), torch.stack(prepared_fake, dim=0)  # two [V*B,S,3,H,W]

    @staticmethod
    def _global_mean(local_values: torch.Tensor) -> torch.Tensor:
        """Produce a globally sample-weighted mean under DDP gradient averaging."""
        local_count = local_values.new_tensor(local_values.numel(), dtype=torch.float64)  # []
        global_count = local_count.clone()  # []
        distributed = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if distributed else 1
        if world_size > 1:
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        if float(global_count.item()) <= 0.0:
            raise ValueError("Cannot reduce an empty adversarial tensor.")
        return local_values.sum() * (world_size / global_count.to(dtype=local_values.dtype))  # []

    def _generator_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        unreduced = -F.logsigmoid(fake_logits)  # [B,L]
        return self._global_mean(unreduced)  # []

    def _discriminator_base_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        real_targets = (1.0 - torch.randn_like(real_logits).abs() * 0.15).clamp_min(0.7)  # [B,L]
        fake_targets = (torch.randn_like(fake_logits).abs() * 0.15).clamp_max(0.3)  # [B,L]
        real_loss = F.binary_cross_entropy_with_logits(real_logits, real_targets, reduction="none")  # [B,L]
        fake_loss = F.binary_cross_entropy_with_logits(fake_logits, fake_targets, reduction="none")  # [B,L]
        return self._global_mean(real_loss) + self._global_mean(fake_loss)  # []

    @torch.no_grad()
    def _update_lecam(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> None:
        statistics = torch.stack(
            (
                real_logits.detach().double().sum(),
                fake_logits.detach().double().sum(),
                real_logits.new_tensor(real_logits.numel(), dtype=torch.float64),
                fake_logits.new_tensor(fake_logits.numel(), dtype=torch.float64),
            )
        )  # [4]
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
        if float(statistics[2].item()) <= 0.0 or float(statistics[3].item()) <= 0.0:
            raise ValueError("Cannot update LeCam state from empty logits.")
        real_mean = statistics[0] / statistics[2]  # []
        fake_mean = statistics[1] / statistics[3]  # []
        decay = self.config.lecam_decay if int(self.lecam_updates.item()) > 0 else 0.0
        self.lecam_real_ema.mul_(decay).add_(real_mean, alpha=1.0 - decay)  # []
        self.lecam_fake_ema.mul_(decay).add_(fake_mean, alpha=1.0 - decay)  # []
        self.lecam_real_ema.clamp_(-10.0, 10.0)  # []
        self.lecam_fake_ema.clamp_(-10.0, 10.0)  # []
        self.lecam_updates.add_(1)  # []

    def _lecam_regularization(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        real_penalty = F.relu(real_logits - self.lecam_fake_ema.to(real_logits.dtype)).square()  # [B,L]
        fake_penalty = F.relu(self.lecam_real_ema.to(fake_logits.dtype) - fake_logits).square()  # [B,L]
        value = self._global_mean(real_penalty) + self._global_mean(fake_penalty)  # []
        return torch.where(torch.isfinite(value), value, value.new_zeros(()))  # []

    def _forward_without_head_grad(self, videos: torch.Tensor) -> torch.Tensor:
        head_parameters = self.trainable_head_parameters()
        previous_requires_grad = [parameter.requires_grad for parameter in head_parameters]
        for parameter in head_parameters:
            parameter.requires_grad_(False)
        try:
            return self.discriminator(videos)  # [B,L]
        finally:
            for parameter, requires_grad in zip(head_parameters, previous_requires_grad, strict=True):
                parameter.requires_grad_(requires_grad)

    def compute_losses(
        self,
        real_videos: torch.Tensor,
        fake_videos: torch.Tensor,
        *,
        update_discriminator: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """Compute generator loss and an optional detached-fake discriminator loss."""
        num_views = len(self.config.temporal_views)
        if real_videos.shape[0] != fake_videos.shape[0] or fake_videos.shape[0] % num_views != 0:
            raise ValueError(
                "Prepared VideoMAE real/fake batches must have equal sizes divisible by temporal views, "
                f"got {real_videos.shape[0]}, {fake_videos.shape[0]}, and {num_views}."
            )
        samples_per_view = fake_videos.shape[0] // num_views
        fake_logits_for_generator = self._forward_without_head_grad(fake_videos)  # [V*B,L]
        generator_loss = self._generator_loss(fake_logits_for_generator)  # []
        fake_generator_by_view = fake_logits_for_generator.reshape(num_views, samples_per_view, -1)  # [V,B,L]
        metrics: dict[str, torch.Tensor] = {
            "generator": generator_loss.detach(),  # []
            "fake_logits_for_generator": fake_logits_for_generator.detach().float().mean(),  # []
        }
        for view_index, temporal_view in enumerate(self.config.temporal_views):
            view_fake_generator = fake_generator_by_view[view_index].detach().float()  # [B,L]
            metrics[f"generator_{temporal_view}"] = (-F.logsigmoid(view_fake_generator)).mean()  # []
            metrics[f"fake_logits_for_generator_{temporal_view}"] = view_fake_generator.mean()  # []
        if not update_discriminator:
            return generator_loss, None, metrics

        real_logits = self.discriminator(real_videos.detach())  # [B,L]
        fake_logits = self.discriminator(fake_videos.detach())  # [B,L]
        discriminator_base = self._discriminator_base_loss(real_logits, fake_logits)  # []
        lecam = discriminator_base.new_zeros(())  # []
        if self.config.lecam_enabled:
            self._update_lecam(real_logits, fake_logits)
            if int(self.lecam_updates.item()) > 1:
                lecam = self._lecam_regularization(real_logits, fake_logits)  # []
        discriminator_loss = self.config.discriminator_weight * discriminator_base  # []
        discriminator_loss = discriminator_loss + self.config.lecam_weight * lecam  # []
        real_float = real_logits.detach().float()  # [B,L]
        fake_float = fake_logits.detach().float()  # [B,L]
        real_by_view = real_float.reshape(num_views, samples_per_view, -1)  # [V,B,L]
        fake_by_view = fake_float.reshape(num_views, samples_per_view, -1)  # [V,B,L]
        metrics.update(
            {
                "discriminator": discriminator_loss.detach(),  # []
                "discriminator_base": discriminator_base.detach(),  # []
                "lecam": lecam.detach(),  # []
                "real_logits_mean": real_float.mean(),  # []
                "real_logits_std": real_float.std(unbiased=False),  # []
                "fake_logits_mean": fake_float.mean(),  # []
                "fake_logits_std": fake_float.std(unbiased=False),  # []
                "logit_gap": real_float.mean() - fake_float.mean(),  # []
            }
        )
        for view_index, temporal_view in enumerate(self.config.temporal_views):
            view_real = real_by_view[view_index]  # [B,L]
            view_fake = fake_by_view[view_index]  # [B,L]
            metrics[f"real_logits_mean_{temporal_view}"] = view_real.mean()  # []
            metrics[f"fake_logits_mean_{temporal_view}"] = view_fake.mean()  # []
            metrics[f"logit_gap_{temporal_view}"] = view_real.mean() - view_fake.mean()  # []
        return generator_loss, discriminator_loss, metrics


__all__ = [
    "LocalBatchNorm1d",
    "TemporallyConsistentDiffAugment",
    "UniAEVideoMAEAdversary",
    "VideoMAEAdversarialConfig",
    "VideoMAEFeatureDiscriminator",
    "convert_legacy_videomae_state",
    "load_legacy_videomae_backbone",
    "local_temporal_indices",
    "native_square_crop_from_shared_position",
    "uniform_temporal_indices",
]

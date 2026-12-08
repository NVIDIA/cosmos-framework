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

"""I3D feature losses for video reconstruction."""

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.checkpoint.uniae.checkpoint_io import load_torch_checkpoint
from cosmos_framework.evaluation.metrics.inceptionI3d import InceptionI3d
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import stack_with_bounded_inputs

_DEFAULT_I3D_CHECKPOINT_PATH = "s3://bucket/pretrain_model/video_gpt.pt"


class _I3DIntermediateFeatureExtractor(nn.Module):
    """Expose intermediate I3D activations used by AToken's video Gram loss."""

    def __init__(self, checkpoint_path: str | None = _DEFAULT_I3D_CHECKPOINT_PATH) -> None:
        super().__init__()
        self.i3d = InceptionI3d(400, in_channels=3)
        if checkpoint_path is not None:
            state_dict = load_torch_checkpoint(checkpoint_path, map_location="cpu")
            self.i3d.load_state_dict(state_dict)
        self.i3d.eval()
        for param in self.i3d.parameters():
            param.requires_grad = False

    def forward(self, videos: torch.Tensor) -> list[torch.Tensor]:
        """Return intermediate activations for ``videos`` shaped [B,3,T,H,W]."""
        features: list[torch.Tensor] = []
        activation = videos  # [B,3,T,H,W]
        previous_endpoint = ""
        for endpoint in self.i3d.VALID_ENDPOINTS:
            if endpoint in self.i3d.end_points:
                activation = self.i3d._modules[endpoint](activation)  # [B,C,T,H,W]
            if "MaxPool" in previous_endpoint:
                features.append(activation)  # [B,C,T,H,W]
            previous_endpoint = endpoint
        pooled = self.i3d.avg_pool(activation)  # [B,C,T,1,1]
        features.append(pooled)  # [B,C,T,1,1]
        return features


class I3DVideoFeatureLoss(nn.Module):
    """Video Gram and feature reconstruction loss over frozen I3D activations."""

    def __init__(
        self,
        checkpoint_path: str | None = _DEFAULT_I3D_CHECKPOINT_PATH,
        crop_num_frames: int = 16,
        crop_size: int = 224,
        feature_layers: Sequence[int] | None = None,
        feature_extractor: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if crop_num_frames <= 0:
            raise ValueError(f"crop_num_frames must be positive, got {crop_num_frames}")
        if crop_size <= 0:
            raise ValueError(f"crop_size must be positive, got {crop_size}")

        self.crop_num_frames = crop_num_frames
        self.crop_size = crop_size
        self.feature_layers = list(feature_layers if feature_layers is not None else [0, 1])
        self.feature_extractor = (
            feature_extractor
            if feature_extractor is not None
            else _I3DIntermediateFeatureExtractor(checkpoint_path=checkpoint_path)
        )
        self.feature_extractor.eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

    @staticmethod
    def _gram_matrix(features: torch.Tensor) -> torch.Tensor:  # features: [B,C,...], returns [B,C,C]
        batch_size, channels = features.shape[:2]
        flattened = features.reshape(batch_size, channels, -1).float()  # [B,C,N]
        gram = torch.bmm(flattened, flattened.transpose(1, 2))  # [B,C,C]
        return gram / flattened.shape[-1]

    @staticmethod
    def _pad_temporal(video: torch.Tensor, target_frames: int) -> torch.Tensor:
        num_frames = video.shape[0]
        if num_frames >= target_frames:
            return video
        if num_frames == 1:
            repeat_count = target_frames - num_frames
            padding = video.repeat(repeat_count, 1, 1, 1)  # [P,C,H,W]
            return torch.cat([video, padding], dim=0)  # [T+P,C,H,W]

        padding_count = target_frames - num_frames
        if num_frames == 2:
            reflection = torch.tensor([0, 1], device=video.device, dtype=torch.long)  # [R]
        else:
            reflection = torch.arange(num_frames - 2, -1, -1, device=video.device)  # [R]
            forward = torch.arange(1, num_frames - 1, device=video.device)  # [F]
            reflection = torch.cat([reflection, forward], dim=0)  # [R+F]
        repeat_count = padding_count // reflection.numel() + 1
        indices = reflection.repeat(repeat_count)[:padding_count]  # [P]
        padding = video.index_select(0, indices)  # [P,C,H,W]
        return torch.cat([video, padding], dim=0)  # [T+P,C,H,W]

    @staticmethod
    def _resize_spatial_if_needed(video: torch.Tensor, crop_size: int) -> torch.Tensor:
        height, width = video.shape[-2:]
        target_height = max(height, crop_size)
        target_width = max(width, crop_size)
        if target_height == height and target_width == width:
            return video
        return F.interpolate(
            video,
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )  # [T,C,H',W']

    def _paired_random_crop(
        self,
        original: torch.Tensor,  # [T,C,H,W]
        reconstructed: torch.Tensor,  # [T,C,H,W]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if original.shape != reconstructed.shape:
            raise ValueError(f"Paired videos must have identical shape, got {original.shape} and {reconstructed.shape}")

        # Preserve larger frames and sample a paired local crop; this is a local
        # style/perceptual signal, not canonical full-frame I3D preprocessing.
        original = self._resize_spatial_if_needed(original, self.crop_size)  # [T,C,H',W']
        reconstructed = self._resize_spatial_if_needed(reconstructed, self.crop_size)  # [T,C,H',W']
        original = self._pad_temporal(original, self.crop_num_frames)  # [T',C,H',W']
        reconstructed = self._pad_temporal(reconstructed, self.crop_num_frames)  # [T',C,H',W']

        num_frames, _, height, width = original.shape
        max_t = num_frames - self.crop_num_frames
        max_h = height - self.crop_size
        max_w = width - self.crop_size
        t_start = int(torch.randint(max_t + 1, (), device=original.device).item()) if max_t > 0 else 0
        h_start = int(torch.randint(max_h + 1, (), device=original.device).item()) if max_h > 0 else 0
        w_start = int(torch.randint(max_w + 1, (), device=original.device).item()) if max_w > 0 else 0

        original_crop = original[
            t_start : t_start + self.crop_num_frames,
            :,
            h_start : h_start + self.crop_size,
            w_start : w_start + self.crop_size,
        ]  # [T,C,S,S]
        reconstructed_crop = reconstructed[
            t_start : t_start + self.crop_num_frames,
            :,
            h_start : h_start + self.crop_size,
            w_start : w_start + self.crop_size,
        ]  # [T,C,S,S]
        return original_crop, reconstructed_crop

    def _prepare_batch(
        self,
        original_videos: list[torch.Tensor],  # list[[T,C,H,W]]
        reconstructed_videos: list[torch.Tensor],  # list[[T,C,H,W]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(original_videos) != len(reconstructed_videos):
            raise ValueError(
                f"Video lists must have the same length, got {len(original_videos)} and {len(reconstructed_videos)}"
            )
        if not original_videos:
            raise ValueError("Video lists must be non-empty")

        original_crops: list[torch.Tensor] = []
        reconstructed_crops: list[torch.Tensor] = []
        for original, reconstructed in zip(original_videos, reconstructed_videos, strict=True):
            original_crop, reconstructed_crop = self._paired_random_crop(original, reconstructed)
            original_crops.append(original_crop)  # [T,C,S,S]
            reconstructed_crops.append(reconstructed_crop)  # [T,C,S,S]

        original_batch = (
            stack_with_bounded_inputs(original_crops, dim=0).permute(0, 2, 1, 3, 4).contiguous()
        )  # [B,C,T,S,S]
        reconstructed_batch = (
            stack_with_bounded_inputs(reconstructed_crops, dim=0).permute(0, 2, 1, 3, 4).contiguous()
        )  # [B,C,T,S,S]
        return original_batch, reconstructed_batch

    def forward(
        self,
        original_videos: list[torch.Tensor],  # list[[T,C,H,W]]
        reconstructed_videos: list[torch.Tensor],  # list[[T,C,H,W]]
    ) -> tuple[torch.Tensor, torch.Tensor]:  # returns [B], [B]
        # Inputs are tokenizer pixel-space videos in [-1,1], which is exactly
        # the range InceptionI3d.forward produces after its [0,1] preprocessing.
        self.feature_extractor.eval()
        original_batch, reconstructed_batch = self._prepare_batch(original_videos, reconstructed_videos)
        original_batch = original_batch.float()
        reconstructed_batch = reconstructed_batch.float()

        original_features = self.feature_extractor(original_batch)  # list[[B,C,T,H,W]]
        reconstructed_features = self.feature_extractor(reconstructed_batch)  # list[[B,C,T,H,W]]

        gram_loss = original_batch.new_zeros(original_batch.shape[0], dtype=torch.float32)  # [B]
        feature_loss = original_batch.new_zeros(original_batch.shape[0], dtype=torch.float32)  # [B]
        for layer_idx in self.feature_layers:
            original_feature = original_features[layer_idx]  # [B,C,T,H,W]
            reconstructed_feature = reconstructed_features[layer_idx]  # [B,C,T,H,W]
            original_gram = self._gram_matrix(original_feature)  # [B,C,C]
            reconstructed_gram = self._gram_matrix(reconstructed_feature)  # [B,C,C]
            gram_loss = gram_loss + torch.mean(torch.abs(reconstructed_gram - original_gram), dim=(1, 2))  # [B]
            reduce_dims = tuple(range(1, reconstructed_feature.ndim))
            feature_loss = feature_loss + torch.mean(
                torch.abs(reconstructed_feature.float() - original_feature.float()),
                dim=reduce_dims,
            )  # [B]

        return gram_loss, feature_loss

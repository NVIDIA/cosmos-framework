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

"""CLIP-based perceptual loss.

Uses CLIP vision transformer features to compute perceptual similarity.
"""

import importlib
import os

import torch
import torch.nn.functional as F
from torch import nn


def normalize_tensor(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize tensor along the last dimension.

    Args:
        x: Input tensor.
        eps: Small constant for numerical stability.

    Returns:
        Normalized tensor.
    """
    norm_factor = torch.sqrt(torch.sum(x**2, dim=-1, keepdim=True))
    return x / (norm_factor + eps)


def replace_layer_norm(model: nn.Module) -> nn.Module:
    """Recursively replace CLIP LayerNorm instances with nn.LayerNorm.

    Args:
        model: A PyTorch model or module.

    Returns:
        Model with replaced LayerNorm layers.
    """
    for name, child in model.named_children():
        if isinstance(child, nn.LayerNorm):
            new_layer = nn.LayerNorm(
                normalized_shape=child.normalized_shape,
                eps=child.eps,
                elementwise_affine=child.elementwise_affine,
                device=child.weight.device if child.elementwise_affine else None,
                dtype=child.weight.dtype if child.elementwise_affine else None,
            )
            if child.elementwise_affine:
                new_layer.weight.data.copy_(child.weight.data)
                new_layer.bias.data.copy_(child.bias.data)
            setattr(model, name, new_layer)
        else:
            replace_layer_norm(child)
    return model


class VisionTransformerWithActivations(nn.Module):
    """CLIP Vision Transformer that returns intermediate activations."""

    def __init__(self, clip_model: nn.Module) -> None:
        """Initialize with a CLIP model.

        Args:
            clip_model: Loaded CLIP model.
        """
        super().__init__()
        self.vision_model = replace_layer_norm(clip_model.visual)

    def interpolate_pos_encoding(self, x: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
        """Interpolate position encoding for variable input sizes.

        Args:
            x: Input tensor of shape (B, N+1, D) where N is num patches.
            pos_embed: Position embedding tensor.

        Returns:
            Interpolated position embedding.
        """
        num_patches = x.shape[1] - 1  # subtract 1 for class token
        dim = pos_embed.shape[-1]

        cls_pos_embed = pos_embed[0:1]
        patch_pos_embed = pos_embed[1:]

        h = w = int(num_patches**0.5)
        original_h = original_w = int((patch_pos_embed.shape[0]) ** 0.5)

        patch_pos_embed = patch_pos_embed.reshape(1, original_h, original_w, dim).permute(0, 3, 1, 2)

        patch_pos_embed = F.interpolate(patch_pos_embed, size=(h, w), mode="bicubic", align_corners=False)

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(num_patches, dim)
        return torch.cat((cls_pos_embed, patch_pos_embed), dim=0)

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass returning final output and intermediate activations.

        Args:
            x: Input image tensor of shape (B, 3, H, W).

        Returns:
            Tuple of (final_output, list_of_activations).
        """
        # CLIP model is loaded in float32, cast input to match
        # Perceptual losses work better in float32 anyway
        x = x.float()

        x = self.vision_model.conv1(x)  # (B, width, grid, grid)
        x = x.reshape(x.shape[0], x.shape[1], -1)  # (B, width, grid^2)
        x = x.permute(0, 2, 1)  # (B, grid^2, width)

        x = torch.cat(
            [
                self.vision_model.class_embedding.to(x.dtype)
                + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
                x,
            ],
            dim=1,
        )  # (B, grid^2 + 1, width)

        interpolated_pos_embed = self.interpolate_pos_encoding(x, self.vision_model.positional_embedding)
        x = x + interpolated_pos_embed.to(x.dtype)
        x = self.vision_model.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        activations = []
        for resblock in self.vision_model.transformer.resblocks:
            x = resblock(x)
            activations.append(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.vision_model.ln_post(x[:, 0, :])

        if self.vision_model.proj is not None:
            x = x @ self.vision_model.proj

        return x, activations

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Compute perceptual distance between two images.

        Args:
            x0: First image tensor of shape (B, 3, H, W).
            x1: Second image tensor of shape (B, 3, H, W).

        Returns:
            Perceptual distance tensor of shape (B,).
        """
        _, act0 = self._forward(x0)
        _, act1 = self._forward(x1)

        diffs = {}
        num = len(act0)
        for i in range(num):
            diffs[i] = (normalize_tensor(act0[i]) - normalize_tensor(act1[i])) ** 2

        res = [torch.sum(diffs[i], dim=-1, keepdim=True).mean(0) for i in range(num)]
        res = (sum(res) / num).reshape(-1)
        return res


def load_clip_vision_model_with_activations(
    pretrained: bool = True, model_name: str = "ViT-B/32"
) -> VisionTransformerWithActivations:
    """Load CLIP vision model configured to return activations.

    Args:
        pretrained: Whether to use pretrained weights.
        model_name: CLIP model name (e.g., "ViT-B/32").

    Returns:
        VisionTransformerWithActivations model.
    """
    try:
        clip_module = importlib.import_module("clip")
    except ModuleNotFoundError as error:
        if error.name != "clip":
            raise
        raise ModuleNotFoundError(
            "CLIP perceptual loss requires the optional OpenAI CLIP package; "
            "install it from https://github.com/openai/CLIP."
        ) from error

    model, _ = clip_module.load(
        model_name,
        device="cpu",
        jit=False,
        download_root=os.environ.get("TOKENIZER_CLIP_CACHE_DIR"),
    )
    vision_model = VisionTransformerWithActivations(model)

    if pretrained:
        for param in vision_model.parameters():
            param.requires_grad = False

    return vision_model

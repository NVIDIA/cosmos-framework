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

"""Gram matrix loss for style transfer.

Uses VGG19 features to compute Gram matrix-based style loss.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms

from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.cudnn import (
    run_frozen_loss_with_cudnn_benchmark,
)


class GramMatrixLoss(nn.Module):
    """Gram matrix loss using VGG19 features for style matching."""

    def __init__(
        self,
        alpha_l: list[float] | None = None,
        requires_grad: bool = False,
        channels_last: bool = False,
        cudnn_benchmark: bool | None = None,
    ) -> None:
        """Initialize GramMatrixLoss.

        Args:
            alpha_l: Layer weights for each VGG layer. If None or wrong length,
                defaults to [1.0, 1.0, 1.0, 1.0].
            requires_grad: Whether to compute gradients for VGG weights.
            channels_last: Whether the frozen loss module and each 4-D input
                should use channels-last memory format. Disabled by default to
                preserve historical execution and exact-resume recipes.
            cudnn_benchmark: Optional loss-local cuDNN convolution benchmark
                policy. ``None`` inherits the process setting. ``False`` avoids
                repeated autotuning for native-resolution shapes while leaving
                tokenizer-model convolutions unchanged.
        """
        super().__init__()

        if (channels_last or cudnn_benchmark is not None) and requires_grad:
            raise ValueError("Channels-last or loss-local cuDNN Gram execution requires frozen VGG weights.")

        # Load pretrained VGG19
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        self.vgg: nn.Sequential = vgg

        # Keep the historical convolution indices as the public selection.
        # Torchvision's following ReLUs are in-place, so the retained tensors
        # contain post-ReLU values by the time Gram matrices are computed.
        self.feature_layers: list[int] = [2, 7, 12, 21]

        # Freeze VGG parameters
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

        # Layer weights
        if alpha_l is None or len(alpha_l) != len(self.feature_layers):
            self.alpha_l: list[float] = [1.0] * len(self.feature_layers)
        else:
            self.alpha_l = alpha_l

        # ImageNet normalization
        self.to_normalized: transforms.Normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        self.channels_last: bool = channels_last
        self.cudnn_benchmark: bool | None = cudnn_benchmark
        if self.channels_last:
            with torch.no_grad():
                for parameter in self.parameters():
                    if parameter.ndim == 4:
                        parameter.data = parameter.data.to(memory_format=torch.channels_last)  # [Co,Ci,Kh,Kw]

    def gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Gram matrix for input feature tensor.

        Args:
            x: Feature tensor of shape (B, C, H, W).

        Returns:
            Gram matrix of shape (B, C, C).
        """
        B, C, H, W = x.size()
        features = x.view(B, C, H * W)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram.div(C * H * W)

    def get_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract VGG features at desired layers.

        Args:
            x: Input image tensor of shape (B, 3, H, W).

        Returns:
            List of feature tensors from selected VGG layers.
        """
        features: list[torch.Tensor] = []
        final_feature_layer = max(self.feature_layers)
        for i, layer in enumerate(self.vgg):
            x = layer(x)  # [B,Ci,Hi,Wi]
            if i in self.feature_layers:
                features.append(x)
            if i >= final_feature_layer:
                # Historical traversal continued through the following
                # in-place ReLU, mutating the retained convolution output. Run
                # only that layer before stopping so feature values and public
                # layer indices both remain backward compatible.
                next_layer_index = i + 1
                if next_layer_index < len(self.vgg):
                    next_layer = self.vgg[next_layer_index]
                    if isinstance(next_layer, nn.ReLU) and next_layer.inplace:
                        x = next_layer(x)  # [B,Ci,Hi,Wi]
                break
        return features

    def _forward_impl(
        self,
        x_recon: torch.Tensor,  # [B,3,H,W]
        x_orig: torch.Tensor,  # [B,3,H,W]
    ) -> torch.Tensor:  # returns: [B]
        """Compute Gram matrix loss between reconstructed and original images.

        Args:
            x_recon: Reconstructed images of shape (B, 3, H, W) in [-1, 1].
            x_orig: Original images of shape (B, 3, H, W) in [-1, 1].

        Returns:
            Gram matrix loss tensor of shape (B,).
        """
        # VGG19 is loaded in float32, cast inputs to match
        # Perceptual losses work better in float32 anyway
        if self.channels_last:
            x_recon = x_recon.to(dtype=torch.float32, memory_format=torch.channels_last)  # [B,3,H,W]
            x_orig = x_orig.to(dtype=torch.float32, memory_format=torch.channels_last)  # [B,3,H,W]
        else:
            x_recon = x_recon.float()  # [B,3,H,W]
            x_orig = x_orig.float()  # [B,3,H,W]

        # Normalize inputs from [-1, 1] to ImageNet range
        x_recon = x_recon / 2 + 0.5  # [B,3,H,W]
        x_orig = x_orig / 2 + 0.5  # [B,3,H,W]
        x_recon = self.to_normalized(x_recon)  # [B,3,H,W]
        x_orig = self.to_normalized(x_orig)  # [B,3,H,W]

        # Get features from the configured layers
        feats_recon = self.get_features(x_recon)
        feats_orig = self.get_features(x_orig)

        # Initialize loss (keeping batch dimension)
        total_loss = torch.zeros(x_recon.size(0), device=x_recon.device)

        # Compute Gram matrix loss for each layer
        for feat_recon, feat_orig, alpha in zip(feats_recon, feats_orig, self.alpha_l):
            gram_recon = self.gram_matrix(feat_recon)
            gram_orig = self.gram_matrix(feat_orig)

            layer_loss = alpha * torch.mean(torch.abs(gram_recon - gram_orig), dim=[1, 2])
            total_loss += layer_loss

        return total_loss

    def forward(
        self,
        x_recon: torch.Tensor,  # [B,3,H,W]
        x_orig: torch.Tensor,  # [B,3,H,W]
    ) -> torch.Tensor:  # returns: [B]
        """Compute Gram loss under the configured loss-local cuDNN policy."""
        return run_frozen_loss_with_cudnn_benchmark(  # [B]
            self._forward_impl,
            x_recon,
            x_orig,
            cudnn_benchmark=self.cudnn_benchmark,
        )

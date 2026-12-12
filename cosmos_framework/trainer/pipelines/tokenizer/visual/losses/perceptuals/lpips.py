# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""LPIPS (Learned Perceptual Image Patch Similarity) loss.

Based on: https://github.com/richzhang/PerceptualSimilarity
"""

import importlib.util
import os
import pickle
from collections import namedtuple

import torch
from loguru import logger as logging
from torch import nn
from torchvision import models

from cosmos_framework.checkpoint.uniae.checkpoint_io import load_torch_checkpoint
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.cudnn import (
    run_frozen_loss_with_cudnn_benchmark,
)

# Default path to pretrained LPIPS weights (resolved from the installed `lpips` package,
# which ships the identical v0.1/vgg.pth checkpoint under BSD-2-Clause).
_BUNDLED_LPIPS_FALLBACK = os.path.join(os.path.dirname(__file__), "lpips.pt")
_LPIPS_WEIGHTS_ENV_VAR = "TOKENIZER_LPIPS_WEIGHTS_PATH"
_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _resolve_default_lpips_weights_path() -> str:
    """Resolve the default LPIPS v0.1 VGG weights from the installed ``lpips`` package."""
    spec = importlib.util.find_spec("lpips")
    if spec is not None and spec.origin is not None:
        candidate = os.path.join(os.path.dirname(spec.origin), "weights", "v0.1", "vgg.pth")
        if os.path.exists(candidate):
            return candidate
    return _BUNDLED_LPIPS_FALLBACK


_DEFAULT_LPIPS_WEIGHTS = _resolve_default_lpips_weights_path()


def _resolve_lpips_weights_path(pretrained_weights_path: str | None) -> str:
    """Resolve the LPIPS checkpoint path.

    Args:
        pretrained_weights_path: Optional explicit checkpoint path.

    Returns:
        The checkpoint path to load.
    """
    if pretrained_weights_path is not None:
        return pretrained_weights_path
    return os.environ.get(_LPIPS_WEIGHTS_ENV_VAR, _resolve_default_lpips_weights_path())


def _is_git_lfs_pointer(weights_path: str) -> bool:
    """Return whether a file is a Git LFS pointer instead of checkpoint bytes."""
    try:
        with open(weights_path, "rb") as weights_file:
            return weights_file.read(len(_GIT_LFS_POINTER_PREFIX)).startswith(_GIT_LFS_POINTER_PREFIX)
    except OSError:
        return False


def _validate_lpips_state_dict(state_dict: object, weights_path: str) -> None:
    """Validate that the loaded checkpoint looks like LPIPS linear weights."""
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected LPIPS checkpoint to be a state_dict, got {type(state_dict).__name__}")

    expected_keys = {f"lin{index}.model.1.weight" for index in range(5)}
    missing_keys = sorted(expected_keys.difference(state_dict))
    if missing_keys:
        raise KeyError(f"LPIPS checkpoint at {weights_path} is missing expected keys: {', '.join(missing_keys)}")

    for key in sorted(expected_keys):
        weight = state_dict[key]  # [1,C,1,1]
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"LPIPS checkpoint entry {key} must be a tensor, got {type(weight).__name__}")
        if torch.any(weight < 0):
            min_weight = float(weight.min().detach().cpu())  # []
            raise ValueError(
                f"LPIPS checkpoint at {weights_path} has negative linear weights in {key} "
                f"(min={min_weight:.6g}); this can produce negative perceptual distances."
            )


class ScalingLayer(nn.Module):
    """Scaling layer for LPIPS preprocessing."""

    def __init__(self) -> None:
        """Initialize scaling layer with ImageNet statistics."""
        super().__init__()
        self.register_buffer("shift", torch.Tensor([-0.030, -0.088, -0.188])[None, :, None, None])
        self.register_buffer("scale", torch.Tensor([0.458, 0.448, 0.450])[None, :, None, None])

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        """Apply scaling transformation.

        Args:
            inp: Input tensor of shape (B, 3, H, W) in [-1, 1] range.

        Returns:
            Scaled tensor.
        """
        return (inp - self.shift) / self.scale


class NetLinLayer(nn.Module):
    """A single linear layer which does a 1x1 conv for LPIPS."""

    def __init__(self, chn_in: int, chn_out: int = 1, use_dropout: bool = False) -> None:
        """Initialize NetLinLayer.

        Args:
            chn_in: Number of input channels.
            chn_out: Number of output channels.
            use_dropout: Whether to use dropout.
        """
        super().__init__()
        layers = [nn.Dropout()] if use_dropout else []
        layers += [nn.Conv2d(chn_in, chn_out, 1, stride=1, padding=0, bias=False)]
        self.model = nn.Sequential(*layers)


class VGG16Features(nn.Module):
    """VGG16 feature extractor for LPIPS."""

    def __init__(self, requires_grad: bool = False) -> None:
        """Initialize VGG16 feature extractor.

        Args:
            requires_grad: Whether to compute gradients for VGG weights.
        """
        super().__init__()
        vgg_pretrained_features = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features

        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5 = nn.Sequential()

        for x in range(4):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(4, 9):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(9, 16):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(16, 23):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(23, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])

        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Extract VGG16 features at multiple layers.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Named tuple with features from 5 VGG layers.
        """
        h = self.slice1(x)
        h_relu1_2 = h
        h = self.slice2(h)
        h_relu2_2 = h
        h = self.slice3(h)
        h_relu3_3 = h
        h = self.slice4(h)
        h_relu4_3 = h
        h = self.slice5(h)
        h_relu5_3 = h

        VggOutputs = namedtuple("VggOutputs", ["relu1_2", "relu2_2", "relu3_3", "relu4_3", "relu5_3"])
        return VggOutputs(h_relu1_2, h_relu2_2, h_relu3_3, h_relu4_3, h_relu5_3)


def normalize_tensor(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize tensor along channel dimension.

    Args:
        x: Input tensor.
        eps: Small constant for numerical stability.

    Returns:
        Normalized tensor.
    """
    norm_factor = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True))
    return x / (norm_factor + eps)


def spatial_average(x: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    """Compute spatial average of tensor.

    Args:
        x: Input tensor of shape (B, C, H, W).
        keepdim: Whether to keep spatial dimensions.

    Returns:
        Spatially averaged tensor.
    """
    return x.mean([2, 3], keepdim=keepdim)


class LPIPS(nn.Module):
    """Learned Perceptual Image Patch Similarity (LPIPS) loss.

    Uses VGG16 features with learned linear layers to compute perceptual distance.
    The linear layers are trained on human perceptual judgments.
    """

    def __init__(
        self,
        use_dropout: bool = True,
        pretrained: bool = True,
        pretrained_weights_path: str | None = None,
        channels_last: bool = False,
        cudnn_benchmark: bool | None = None,
        validate_nonnegative_once: bool = False,
    ) -> None:
        """Initialize LPIPS.

        Args:
            use_dropout: Whether to use dropout in linear layers.
            pretrained: Whether to load pretrained LPIPS weights. Default True.
            pretrained_weights_path: Path to pretrained LPIPS weights. If None
                and pretrained=True, uses default weights bundled with the module.
            channels_last: Whether the frozen loss module and each 4-D input
                should use channels-last memory format. Disabled by default to
                preserve historical execution and exact-resume recipes.
            cudnn_benchmark: Optional loss-local cuDNN convolution benchmark
                policy. ``None`` inherits the process setting. ``False`` avoids
                repeated autotuning for native-resolution shapes while leaving
                tokenizer-model convolutions unchanged.
            validate_nonnegative_once: Whether to validate the pretrained
                distance only on the first forward. Disabled by default to
                preserve historical every-forward diagnostics. Native training
                can opt in to avoid synchronizing every perceptual chunk.
        """
        super().__init__()
        self.scaling_layer = ScalingLayer()
        self.chns = [64, 128, 256, 512, 512]  # VGG16 feature channels
        self.net = VGG16Features(requires_grad=False)

        self.lin0 = NetLinLayer(self.chns[0], use_dropout=use_dropout)
        self.lin1 = NetLinLayer(self.chns[1], use_dropout=use_dropout)
        self.lin2 = NetLinLayer(self.chns[2], use_dropout=use_dropout)
        self.lin3 = NetLinLayer(self.chns[3], use_dropout=use_dropout)
        self.lin4 = NetLinLayer(self.chns[4], use_dropout=use_dropout)
        self._expects_nonnegative_distance = bool(pretrained)
        self.validate_nonnegative_once: bool = validate_nonnegative_once
        self._validated_nonnegative_distance: bool = False

        # Load pretrained weights
        if pretrained:
            weights_path = _resolve_lpips_weights_path(pretrained_weights_path)
            self.load_from_pretrained(weights_path)

        # Freeze all parameters
        for param in self.parameters():
            param.requires_grad = False

        self.channels_last: bool = channels_last
        self.cudnn_benchmark: bool | None = cudnn_benchmark
        if self.channels_last:
            with torch.no_grad():
                for parameter in self.parameters():
                    if parameter.ndim == 4:
                        parameter.data = parameter.data.to(memory_format=torch.channels_last)  # [Co,Ci,Kh,Kw]

    def load_from_pretrained(self, weights_path: str | None = None) -> None:
        """Load pretrained LPIPS weights.

        Args:
            weights_path: Path to pretrained weights file. If None, uses default.
        """
        weights_path = _resolve_lpips_weights_path(weights_path)

        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"LPIPS weights not found at {weights_path}. "
                f"Install the `lpips` package (train extra) or set {_LPIPS_WEIGHTS_ENV_VAR}."
            )

        if _is_git_lfs_pointer(weights_path):
            raise RuntimeError(
                f"LPIPS weights at {weights_path} are a Git LFS pointer, not the checkpoint bytes. "
                f"Run `git lfs pull --include={weights_path}` or set {_LPIPS_WEIGHTS_ENV_VAR} "
                "to a valid LPIPS checkpoint."
            )

        try:
            state_dict = load_torch_checkpoint(weights_path, map_location="cpu")
        except (EOFError, OSError, pickle.UnpicklingError, RuntimeError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"Failed to load LPIPS weights from {weights_path}. "
                "Expected a torch checkpoint containing the LPIPS linear-layer state_dict."
            ) from error

        _validate_lpips_state_dict(state_dict, weights_path)
        result = self.load_state_dict(state_dict, strict=False)
        self._expects_nonnegative_distance = True
        self._validated_nonnegative_distance = False
        logging.info(f"Loaded LPIPS loss weights: {result}")

    def _forward_impl(
        self,
        input: torch.Tensor,  # [B,3,H,W]
        target: torch.Tensor,  # [B,3,H,W]
    ) -> torch.Tensor:  # returns: [B,1,1,1]
        """Compute LPIPS distance between input and target.

        Args:
            input: Reconstructed image tensor of shape (B, 3, H, W) in [-1, 1].
            target: Target image tensor of shape (B, 3, H, W) in [-1, 1].

        Returns:
            LPIPS distance tensor of shape (B,) or (B, 1, 1, 1).
        """
        # VGG16 is loaded in float32, cast inputs to match. Keep this cast in
        # sync with the -1e-6 negative-distance tolerance below.
        # Perceptual losses work better in float32 anyway
        if self.channels_last:
            input = input.to(dtype=torch.float32, memory_format=torch.channels_last)  # [B,3,H,W]
            target = target.to(dtype=torch.float32, memory_format=torch.channels_last)  # [B,3,H,W]
        else:
            input = input.float()  # [B,3,H,W]
            target = target.float()  # [B,3,H,W]

        in0_input = self.scaling_layer(input)
        in1_input = self.scaling_layer(target)

        outs0 = self.net(in0_input)
        outs1 = self.net(in1_input)

        feats0, feats1, diffs = {}, {}, {}
        lins = [self.lin0, self.lin1, self.lin2, self.lin3, self.lin4]

        for kk in range(len(self.chns)):
            feats0[kk] = normalize_tensor(outs0[kk])
            feats1[kk] = normalize_tensor(outs1[kk])
            diffs[kk] = (feats0[kk] - feats1[kk]) ** 2

        res = [spatial_average(lins[kk].model(diffs[kk]), keepdim=True) for kk in range(len(self.chns))]

        val = res[0]
        for idx in range(1, len(self.chns)):
            val += res[idx]

        should_validate_distance = self._expects_nonnegative_distance and (
            not self.validate_nonnegative_once or not self._validated_nonnegative_distance
        )
        if should_validate_distance:
            negative_distance = val < -1e-6  # [B,1,1,1]
            has_negative_distance = torch.any(negative_distance)  # []
            if has_negative_distance:
                min_value_tensor = val.min().detach()  # []
                min_value = float(min_value_tensor.cpu())
                raise RuntimeError(
                    "LPIPS produced a negative distance "
                    f"(min={min_value:.6g}). Check that pretrained LPIPS weights were loaded correctly."
                )
            self._validated_nonnegative_distance = True

        return val

    def forward(
        self,
        input: torch.Tensor,  # [B,3,H,W]
        target: torch.Tensor,  # [B,3,H,W]
    ) -> torch.Tensor:  # returns: [B,1,1,1]
        """Compute LPIPS under the configured loss-local cuDNN policy."""
        return run_frozen_loss_with_cudnn_benchmark(  # [B,1,1,1]
            self._forward_impl,
            input,
            target,
            cudnn_benchmark=self.cudnn_benchmark,
        )

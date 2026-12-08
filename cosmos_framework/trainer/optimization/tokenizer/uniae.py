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

"""Optimizer utilities for tokenizer training.

This module provides:
    - create_param_groups: Create parameter groups with encoder LR multiplier
    - CosineWithEndLR: Cosine scheduler with warmup and minimum end LR
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LRScheduler

from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
    RQBottleneck,
)


def _get_optimizer_layout_placeholder_ids(model: nn.Module) -> set[int]:
    """Return frozen RQ parameters retained for historical optimizer layouts."""
    config = getattr(model, "config", None)
    if not bool(getattr(config, "freeze_continuous_path", False)):
        return set()

    network = getattr(model, "network", None)
    quantizer = getattr(network, "quantizer", None)
    if not isinstance(quantizer, RQBottleneck):
        return set()
    return {id(codebook.weight) for codebook in quantizer.codebooks}


def create_param_groups(
    model: nn.Module,
    base_lr: float,
    encoder_lr_multiplier: float = 0.1,
    latent_proj_lr_multiplier: float = 1.0,
    decoder_lr_multiplier: float = 1.0,
    text_decoder_lr_multiplier: float = 1.0,
    weight_decay: float = 0.1,
    adversarial_discriminator_lr: float | None = None,
    adversarial_discriminator_betas: Sequence[float] | None = None,
    adversarial_discriminator_weight_decay: float = 1.0e-4,
) -> list[dict[str, object]]:
    """Create parameter groups with per-component LR multipliers.

    Separates parameters into groups based on:
    1. Encoder parameters (encoder_lr_multiplier, e.g., 0.0 = frozen)
    2. Encoder-to-latent projection parameters (latent_proj_lr_multiplier)
    3. Text-decoder parameters (text_decoder_lr_multiplier)
    4. Continuous decoder parameters (decoder_lr_multiplier, e.g., 0.01 = gentle tuning)
    5. Other parameters: discrete_decoder, quantizer, etc. (full base_lr)
    6. VideoMAE discriminator heads (their independent AdamW recipe)
    7. Bias/norm vs weight parameters (bias/norm excluded from weight decay)

    Args:
        model: The model to create parameter groups for.
        base_lr: Base learning rate for non-encoder, non-decoder parameters.
        encoder_lr_multiplier: Multiplier for encoder LR (default: 0.1).
        latent_proj_lr_multiplier: Multiplier for encoder-to-latent projection LR.
        text_decoder_lr_multiplier: Multiplier for text decoder LR (default: 1.0).
        decoder_lr_multiplier: Multiplier for continuous decoder LR (default: 1.0).
        weight_decay: Weight decay for weight parameters.
        adversarial_discriminator_lr: Independent learning rate for VideoMAE heads.
        adversarial_discriminator_betas: Independent AdamW betas for VideoMAE heads.
        adversarial_discriminator_weight_decay: Weight decay for every VideoMAE head parameter.

    Returns:
        List of parameter group dictionaries for optimizer.
    """

    # Functions to categorize parameters
    def exclude_from_decay(name: str, param: nn.Parameter) -> bool:
        """Exclude bias, norm, and 1D params from weight decay."""
        return (
            param.ndim < 2 or "bn" in name or "ln" in name or "norm" in name or "bias" in name or "logit_scale" in name
        )

    def is_encoder_param(name: str) -> bool:
        """Check if parameter belongs to encoder."""
        return "encoder" in name.lower()

    def is_latent_proj_param(name: str) -> bool:
        """Check if parameter belongs to the encoder-to-latent projection path."""
        module_path = name.split(".")[:-1]
        if module_path and module_path[0] == "module":
            module_path = module_path[1:]
        return module_path in (
            ["proj"],
            ["post_alignment_proj"],
            ["network", "proj"],
            ["network", "post_alignment_proj"],
        )

    def is_text_decoder_param(name: str) -> bool:
        """Check if parameter belongs to the configured text decoder."""
        return "text_decoder_wrapper.text_decoder." in name

    def is_continuous_decoder_param(name: str) -> bool:
        """Check if parameter belongs to the continuous decoder (not discrete_decoder)."""
        name_lower = name.lower()
        return (
            "decoder" in name_lower
            and "discrete" not in name_lower
            and "encoder" not in name_lower
            and "text_decoder_wrapper" not in name_lower
        )

    def is_adversarial_discriminator_param(name: str) -> bool:
        """Check if a parameter belongs to the trainable VideoMAE heads."""
        return name.startswith("video_adversary.discriminator.heads.")

    encoder_lr = base_lr * encoder_lr_multiplier
    latent_proj_lr = base_lr * latent_proj_lr_multiplier
    decoder_lr = base_lr * decoder_lr_multiplier
    text_decoder_lr = base_lr * text_decoder_lr_multiplier

    # Historical Stage 1.5/2 optimizers included residual-VQ codebook weights
    # because path freezing temporarily marked every quantizer parameter
    # trainable. Keep those now-frozen EMA weights in the same group as inert
    # layout placeholders so old optimizer state remains loadable.
    optimizer_layout_placeholder_ids = _get_optimizer_layout_placeholder_ids(model)

    # Collect parameters into groups
    encoder_no_decay = []
    encoder_decay = []
    latent_proj_no_decay = []
    latent_proj_decay = []
    text_decoder_no_decay = []
    text_decoder_decay = []
    decoder_no_decay = []
    decoder_decay = []
    other_no_decay = []
    other_decay = []
    adversarial_discriminator = []

    for name, param in model.named_parameters():
        if not param.requires_grad and id(param) not in optimizer_layout_placeholder_ids:
            continue

        if is_adversarial_discriminator_param(name):
            adversarial_discriminator.append(param)
            continue

        no_decay = exclude_from_decay(name, param)

        if is_encoder_param(name):
            if no_decay:
                encoder_no_decay.append(param)
            else:
                encoder_decay.append(param)
        elif is_latent_proj_param(name):
            if no_decay:
                latent_proj_no_decay.append(param)
            else:
                latent_proj_decay.append(param)
        elif is_text_decoder_param(name):
            if no_decay:
                text_decoder_no_decay.append(param)
            else:
                text_decoder_decay.append(param)
        elif is_continuous_decoder_param(name):
            if no_decay:
                decoder_no_decay.append(param)
            else:
                decoder_decay.append(param)
        else:
            if no_decay:
                other_no_decay.append(param)
            else:
                other_decay.append(param)

    param_groups = [
        {
            "params": encoder_no_decay,
            "weight_decay": 0.0,
            "lr": encoder_lr,
            "name": "encoder_no_decay",
        },
        {
            "params": encoder_decay,
            "weight_decay": weight_decay,
            "lr": encoder_lr,
            "name": "encoder_decay",
        },
        {
            "params": latent_proj_no_decay,
            "weight_decay": 0.0,
            "lr": latent_proj_lr,
            "name": "latent_proj_no_decay",
        },
        {
            "params": latent_proj_decay,
            "weight_decay": weight_decay,
            "lr": latent_proj_lr,
            "name": "latent_proj_decay",
        },
        {
            "params": text_decoder_no_decay,
            "weight_decay": 0.0,
            "lr": text_decoder_lr,
            "name": "text_decoder_no_decay",
        },
        {
            "params": text_decoder_decay,
            "weight_decay": weight_decay,
            "lr": text_decoder_lr,
            "name": "text_decoder_decay",
        },
        {
            "params": decoder_no_decay,
            "weight_decay": 0.0,
            "lr": decoder_lr,
            "name": "decoder_no_decay",
        },
        {
            "params": decoder_decay,
            "weight_decay": weight_decay,
            "lr": decoder_lr,
            "name": "decoder_decay",
        },
        {
            "params": other_no_decay,
            "weight_decay": 0.0,
            "lr": base_lr,
            "name": "other_no_decay",
        },
        {
            "params": other_decay,
            "weight_decay": weight_decay,
            "lr": base_lr,
            "name": "other_decay",
        },
    ]

    if adversarial_discriminator:
        if adversarial_discriminator_lr is None or adversarial_discriminator_betas is None:
            raise ValueError("VideoMAE discriminator parameters require explicit AdamW learning rate and betas.")
        try:
            discriminator_beta1, discriminator_beta2 = adversarial_discriminator_betas
        except (TypeError, ValueError) as error:
            raise ValueError(
                "VideoMAE discriminator betas must contain exactly two values, "
                f"got {adversarial_discriminator_betas!r}."
            ) from error
        # Hydra materializes tuple configs as ListConfig, which async DCP cannot
        # stage inside an optimizer parameter group.
        normalized_discriminator_betas = (float(discriminator_beta1), float(discriminator_beta2))
        param_groups.append(
            {
                "params": adversarial_discriminator,
                "weight_decay": adversarial_discriminator_weight_decay,
                "lr": adversarial_discriminator_lr,
                "betas": normalized_discriminator_betas,
                "name": "adversarial_discriminator",
            }
        )

    # Filter out empty groups
    param_groups = [g for g in param_groups if len(g["params"]) > 0]

    return param_groups


class CosineWithEndLR(LRScheduler):
    """Cosine annealing scheduler with warmup and minimum end LR.

    Learning rate schedule:
    1. Linear warmup from 0 to base_lr for warmup_steps
    2. Cosine decay from base_lr to end_lr for remaining steps

    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Number of warmup steps.
        total_steps: Total number of training steps.
        end_lr: Minimum learning rate at end of training.
        last_epoch: The index of last epoch (default: -1).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        end_lr: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.end_lr = end_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        """Compute learning rate for current step."""
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            warmup_factor = self.last_epoch / max(1, self.warmup_steps)
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            # Cosine decay to end_lr
            progress = (self.last_epoch - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(1.0, progress)  # Clamp to [0, 1]
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            return [
                min(self.end_lr, base_lr) + max(0.0, base_lr - self.end_lr) * cosine_factor for base_lr in self.base_lrs
            ]

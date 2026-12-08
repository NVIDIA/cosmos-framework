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

"""Image-text contrastive and distillation losses.

This module provides:
    - SiglipDistilLoss: Knowledge distillation from teacher CLIP/SigLIP model
    - ClipLoss: Standard CLIP contrastive loss
    - SigLipLoss: SigLIP sigmoid-based contrastive loss
"""

from typing import Any

import torch
import torch.nn as nn
from torch import distributed as dist
from torch.nn import functional as F

from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import cat_with_bounded_inputs


class _DistributedGlobalMean(torch.autograd.Function):
    """Compute a weighted global mean with DDP-correct local gradients."""

    @staticmethod
    def forward(
        ctx: Any,
        local_mean: torch.Tensor,
        local_count: torch.Tensor,
        global_count: torch.Tensor,
    ) -> torch.Tensor:  # local_mean/local_count/global_count: [], returns: []
        """Return the true global mean while compensating for DDP's gradient average.

        Args:
            ctx: Autograd context.
            local_mean: Mean loss over the local valid samples.
            local_count: Number of local valid samples.
            global_count: Number of valid samples across all ranks.

        Returns:
            Weighted global mean on every rank.
        """
        denominator = global_count.to(dtype=local_mean.dtype).clamp(min=1.0)  # []
        valid_global_count = (global_count > 0).to(dtype=local_mean.dtype)  # []
        local_weight = local_count.to(dtype=local_mean.dtype) / denominator * valid_global_count  # []
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        backward_scale = local_weight * float(world_size)  # []
        ctx.save_for_backward(backward_scale)

        global_mean = local_mean * local_weight  # []
        if dist.is_initialized() and world_size > 1:
            dist.all_reduce(global_mean, op=dist.ReduceOp.SUM)  # []
        return global_mean  # []

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:  # grad_output: []
        """Scale the local gradient so DDP averaging yields the global-mean gradient."""
        (backward_scale,) = ctx.saved_tensors  # []
        return grad_output * backward_scale, None, None  # [], None, None


def _num_processes(accelerator: Any | None) -> int:
    """Return process count for an optional accelerator-like object."""
    if accelerator is None:
        return 1
    return int(getattr(accelerator, "num_processes", 1))


def _process_index(accelerator: Any | None) -> int:
    """Return process index for an optional accelerator-like object."""
    if accelerator is None:
        return 0
    return int(getattr(accelerator, "process_index", 0))


def siglip_distil_gather_features(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    teacher_image_features: torch.Tensor,
    accelerator: Any,
    local_loss: bool = False,
    gather_with_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Gather student, text, and teacher features across processes.

    Handles different batch sizes per device by padding to max batch size.

    Args:
        image_features: Student image features (local_batch_size, feature_dim).
        text_features: Text features (local_batch_size, feature_dim).
        teacher_image_features: Teacher image features (local_batch_size, feature_dim).
        accelerator: Accelerator object with process info.
        local_loss: Whether to compute loss only for local features.
        gather_with_grad: Whether to maintain gradients during gathering.

    Returns:
        Tuple of (all_image, all_text, all_teacher_image, all_masks, local_mask, max_batch_size).
    """
    num_processes = _num_processes(accelerator)
    if num_processes > 1:
        rank = _process_index(accelerator)
        world_size = num_processes

        local_batch_size = image_features.shape[0]
        all_batch_sizes = accelerator.gather(torch.tensor([local_batch_size], device=image_features.device))
        max_batch_size = all_batch_sizes.max().item()

        local_mask = torch.arange(max_batch_size, device=image_features.device) < local_batch_size

        # Pad local features to max batch size
        if local_batch_size < max_batch_size:
            padding_size = max_batch_size - local_batch_size
            image_features = torch.cat(
                [
                    image_features,
                    torch.zeros(
                        (padding_size, image_features.shape[1]),
                        device=image_features.device,
                        dtype=image_features.dtype,
                    ),
                ],
                dim=0,
            )
            text_features = torch.cat(
                [
                    text_features,
                    torch.zeros(
                        (padding_size, text_features.shape[1]),
                        device=text_features.device,
                        dtype=text_features.dtype,
                    ),
                ],
                dim=0,
            )
            teacher_image_features = torch.cat(
                [
                    teacher_image_features,
                    torch.zeros(
                        (padding_size, teacher_image_features.shape[1]),
                        device=teacher_image_features.device,
                        dtype=teacher_image_features.dtype,
                    ),
                ],
                dim=0,
            )

        all_masks = accelerator.gather(local_mask)

        if gather_with_grad:
            all_image_features = cat_with_bounded_inputs(torch.distributed.nn.all_gather(image_features), dim=0)
            all_text_features = cat_with_bounded_inputs(torch.distributed.nn.all_gather(text_features), dim=0)
            all_teacher_image_features = cat_with_bounded_inputs(
                torch.distributed.nn.all_gather(teacher_image_features), dim=0
            )
        else:
            gathered_image = [torch.zeros_like(image_features) for _ in range(world_size)]
            gathered_text = [torch.zeros_like(text_features) for _ in range(world_size)]
            gathered_teacher = [torch.zeros_like(teacher_image_features) for _ in range(world_size)]
            dist.all_gather(gathered_image, image_features)
            dist.all_gather(gathered_text, text_features)
            dist.all_gather(gathered_teacher, teacher_image_features)

            if not local_loss:
                gathered_image[rank] = image_features
                gathered_text[rank] = text_features
                gathered_teacher[rank] = teacher_image_features

            all_image_features = cat_with_bounded_inputs(gathered_image, dim=0)
            all_text_features = cat_with_bounded_inputs(gathered_text, dim=0)
            all_teacher_image_features = cat_with_bounded_inputs(gathered_teacher, dim=0)

        return (
            all_image_features,
            all_text_features,
            all_teacher_image_features,
            all_masks,
            local_mask,
            max_batch_size,
        )
    else:
        mask = torch.ones(image_features.shape[0], dtype=torch.bool, device=image_features.device)
        return (
            image_features,
            text_features,
            teacher_image_features,
            mask,
            mask,
            image_features.shape[0],
        )


def gather_features(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    accelerator: Any,
    local_loss: bool = False,
    gather_with_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Gather features across processes handling different batch sizes.

    Args:
        image_features: Image features of shape (local_batch_size, feature_dim).
        text_features: Text features of shape (local_batch_size, feature_dim).
        accelerator: Accelerator object with process info.
        local_loss: Whether to compute loss only for local features.
        gather_with_grad: Whether to maintain gradients during gathering.

    Returns:
        Tuple of (all_image_features, all_text_features, all_masks, local_mask, max_batch_size).
    """
    num_processes = _num_processes(accelerator)
    if num_processes > 1:
        rank = _process_index(accelerator)
        world_size = num_processes

        local_batch_size = image_features.shape[0]
        all_batch_sizes = accelerator.gather(torch.tensor([local_batch_size], device=image_features.device))
        max_batch_size = all_batch_sizes.max().item()

        local_mask = torch.arange(max_batch_size, device=image_features.device) < local_batch_size

        # Pad features if needed
        if local_batch_size < max_batch_size:
            padding_size = max_batch_size - local_batch_size
            image_features = torch.cat(
                [
                    image_features,
                    torch.zeros(
                        (padding_size, image_features.shape[1]),
                        device=image_features.device,
                        dtype=image_features.dtype,
                    ),
                ],
                dim=0,
            )
            text_features = torch.cat(
                [
                    text_features,
                    torch.zeros(
                        (padding_size, text_features.shape[1]),
                        device=text_features.device,
                        dtype=text_features.dtype,
                    ),
                ],
                dim=0,
            )

        all_masks = accelerator.gather(local_mask)

        # Check if torch.distributed is actually initialized before using it
        if not dist.is_initialized():
            # Fallback to single-process behavior
            return image_features, text_features, local_mask, local_mask, local_batch_size

        if gather_with_grad:
            all_image_features = cat_with_bounded_inputs(torch.distributed.nn.all_gather(image_features), dim=0)
            all_text_features = cat_with_bounded_inputs(torch.distributed.nn.all_gather(text_features), dim=0)
        else:
            gathered_image = [torch.zeros_like(image_features) for _ in range(world_size)]
            gathered_text = [torch.zeros_like(text_features) for _ in range(world_size)]
            dist.all_gather(gathered_image, image_features)
            dist.all_gather(gathered_text, text_features)

            if not local_loss:
                gathered_image[rank] = image_features
                gathered_text[rank] = text_features

            all_image_features = cat_with_bounded_inputs(gathered_image, dim=0)
            all_text_features = cat_with_bounded_inputs(gathered_text, dim=0)

        return all_image_features, all_text_features, all_masks, local_mask, max_batch_size
    else:
        mask = torch.ones(image_features.shape[0], dtype=torch.bool, device=image_features.device)
        return image_features, text_features, mask, mask, image_features.shape[0]


class SiglipDistilLoss(nn.Module):
    """SigLIP-based knowledge distillation loss with cross-GPU gathering.

    Distills knowledge from a teacher model using KL divergence on logits.
    Features are gathered across all GPUs so that logits are computed against
    the global batch, matching the reference implementation.
    """

    def __init__(
        self,
        local_loss: bool = True,
        gather_with_grad: bool = True,
        temperature: float = 5.0,
    ) -> None:
        """Initialize SiglipDistilLoss.

        Args:
            local_loss: Whether to compute loss using local features vs all gathered features.
            gather_with_grad: Whether to gather with gradients.
            temperature: Temperature for distillation.
        """
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.temperature = temperature

        if self.local_loss and not self.gather_with_grad:
            raise ValueError("gather_with_grad must be True when local_loss is True")

    def get_logits(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
        teacher_image_features: torch.Tensor,
        teacher_logit_scale: torch.Tensor,
        teacher_logit_bias: torch.Tensor,
        accelerator: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Compute logits between image and text features across all GPUs.

        Args:
            image_features: Student image features.
            text_features: Text features.
            logit_scale: Student logit scale.
            logit_bias: Student logit bias.
            teacher_image_features: Teacher image features.
            teacher_logit_scale: Teacher logit scale.
            teacher_logit_bias: Teacher logit bias.
            accelerator: Accelerator object.

        Returns:
            Tuple of (student_logits_image, student_logits_text,
                      teacher_logits_image, teacher_logits_text,
                      all_masks, local_masks, max_batch_size).
        """
        if _num_processes(accelerator) > 1:
            (
                all_image_features,
                all_text_features,
                all_teacher_image_features,
                all_masks,
                local_masks,
                max_batch_size,
            ) = siglip_distil_gather_features(
                image_features,
                text_features,
                teacher_image_features,
                accelerator,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
            )

            logit_scale = logit_scale.to(torch.float32)
            image_features = image_features.to(torch.float32)
            text_features = text_features.to(torch.float32)
            teacher_image_features = teacher_image_features.to(torch.float32)
            all_text_features = all_text_features.to(torch.float32)
            all_image_features = all_image_features.to(torch.float32)
            all_teacher_image_features = all_teacher_image_features.to(torch.float32)

            if self.local_loss:
                logits_per_image = logit_scale * image_features @ all_text_features.T + logit_bias
                logits_per_text = logit_scale * text_features @ all_image_features.T + logit_bias

                teacher_logits_per_image = (
                    teacher_logit_scale * teacher_image_features @ all_text_features.T + teacher_logit_bias
                )
                teacher_logits_per_text = (
                    teacher_logit_scale * text_features @ all_teacher_image_features.T + teacher_logit_bias
                )

            else:
                logits_per_image = logit_scale * all_image_features @ all_text_features.T + logit_bias
                logits_per_text = logits_per_image.T

                teacher_logits_per_image = (
                    teacher_logit_scale * all_teacher_image_features @ all_text_features.T + teacher_logit_bias
                )
                teacher_logits_per_text = teacher_logits_per_image.T

            return (
                logits_per_image,
                logits_per_text,
                teacher_logits_per_image,
                teacher_logits_per_text,
                all_masks,
                local_masks,
                max_batch_size,
            )
        else:
            # Single GPU case
            logit_scale = logit_scale.to(torch.float32)
            image_features = image_features.to(torch.float32)
            text_features = text_features.to(torch.float32)
            teacher_image_features = teacher_image_features.to(torch.float32)

            logits_per_image = logit_scale * image_features @ text_features.T + logit_bias
            logits_per_text = logit_scale * text_features @ image_features.T + logit_bias

            teacher_logits_per_image = (
                teacher_logit_scale * teacher_image_features @ text_features.T + teacher_logit_bias
            )
            teacher_logits_per_text = (
                teacher_logit_scale * text_features @ teacher_image_features.T + teacher_logit_bias
            )

            masks = torch.ones(image_features.shape[0], dtype=torch.bool, device=image_features.device)

            return (
                logits_per_image,
                logits_per_text,
                teacher_logits_per_image,
                teacher_logits_per_text,
                masks,
                masks,
                image_features.shape[0],
            )

    def dist_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        temperature: float = 3.0,
    ) -> torch.Tensor:
        """Compute KL divergence distillation loss.

        Args:
            student_logits: Student model logits.
            teacher_logits: Teacher model logits.
            temperature: Softmax temperature.

        Returns:
            KL divergence loss.
        """
        if student_logits.shape[0] == 0:
            return student_logits.sum() * 0.0  # []
        teacher_soft = (teacher_logits / temperature).softmax(dim=1)  # [B,N]
        student_log_soft = (student_logits / temperature).log_softmax(dim=1)  # [B,N]
        kl_loss = -(teacher_soft * student_log_soft).sum(dim=1).mean()  # []
        return kl_loss  # []

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
        teacher_image_features: torch.Tensor,
        teacher_logit_scale: torch.Tensor,
        teacher_logit_bias: torch.Tensor,
        accelerator: Any,
    ) -> torch.Tensor:
        """Compute distillation loss with cross-GPU feature gathering.

        Args:
            image_features: Student image features.
            text_features: Text features.
            logit_scale: Student logit scale.
            logit_bias: Student logit bias.
            teacher_image_features: Teacher image features.
            teacher_logit_scale: Teacher logit scale.
            teacher_logit_bias: Teacher logit bias.
            accelerator: Accelerator object.

        Returns:
            Distillation loss.
        """
        (
            logits_per_image,
            logits_per_text,
            teacher_logits_per_image,
            teacher_logits_per_text,
            all_masks,
            local_masks,
            max_batch_size,
        ) = self.get_logits(
            image_features,
            text_features,
            logit_scale,
            logit_bias,
            teacher_image_features,
            teacher_logit_scale,
            teacher_logit_bias,
            accelerator,
        )

        # Mask padded positions so they don't affect softmax
        column_mask = all_masks.view(1, -1)
        logits_per_image = logits_per_image.masked_fill(~column_mask, -10000.0)
        teacher_logits_per_image = teacher_logits_per_image.masked_fill(~column_mask, -10000.0)
        logits_per_text = logits_per_text.masked_fill(~column_mask, -10000.0)
        teacher_logits_per_text = teacher_logits_per_text.masked_fill(~column_mask, -10000.0)

        # Compute KL divergence distillation losses
        loss_image = self.dist_loss(logits_per_image, teacher_logits_per_image, self.temperature)  # []
        loss_text = self.dist_loss(logits_per_text, teacher_logits_per_text, self.temperature)  # []

        loss = 0.5 * (loss_image + loss_text)  # []
        if self.local_loss and _num_processes(accelerator) > 1:
            local_count = local_masks.sum()  # []
            global_count = all_masks.sum()  # []
            loss = _DistributedGlobalMean.apply(loss, local_count, global_count)  # []
        return loss  # []


class ClipLoss(nn.Module):
    """Standard CLIP contrastive loss."""

    def __init__(
        self,
        local_loss: bool = True,
        gather_with_grad: bool = True,
    ) -> None:
        """Initialize ClipLoss.

        Args:
            local_loss: Whether to compute loss only for local features.
            gather_with_grad: Whether to gather with gradients.
        """
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad

        if self.local_loss and not self.gather_with_grad:
            raise ValueError("gather_with_grad must be True when local_loss is True")

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
        accelerator: Any,
    ) -> torch.Tensor:
        """Compute CLIP contrastive loss.

        Args:
            image_features: Image features.
            text_features: Text features.
            logit_scale: Logit scale parameter.
            logit_bias: Logit bias parameter.
            accelerator: Accelerator object.

        Returns:
            Contrastive loss.
        """
        device = image_features.device

        (
            all_image_features,
            all_text_features,
            all_masks,
            local_masks,
            max_batch_size,
        ) = gather_features(
            image_features,
            text_features,
            accelerator,
            local_loss=self.local_loss,
            gather_with_grad=self.gather_with_grad,
        )

        logit_scale = logit_scale.to(torch.float32)
        image_features = image_features.to(torch.float32)
        text_features = text_features.to(torch.float32)
        all_text_features = all_text_features.to(torch.float32)
        all_image_features = all_image_features.to(torch.float32)

        if self.local_loss:
            logits_per_image = logit_scale * image_features @ all_text_features.T
            logits_per_text = logit_scale * text_features @ all_image_features.T
        else:
            logits_per_image = logit_scale * all_image_features @ all_text_features.T
            logits_per_text = logits_per_image.T

        # Create labels
        if _num_processes(accelerator) > 1 and self.local_loss:
            rank = _process_index(accelerator)
            prefix_count = rank * max_batch_size
            labels = torch.arange(logits_per_image.shape[0], device=device, dtype=torch.long) + prefix_count
        else:
            labels = torch.arange(logits_per_image.shape[0], device=device, dtype=torch.long)

        # Mask padding
        column_mask = all_masks.view(1, -1)
        logits_per_image = logits_per_image.masked_fill(~column_mask, -10000.0)
        logits_per_text = logits_per_text.masked_fill(~column_mask, -10000.0)

        # Compute loss
        if logits_per_image.shape[0] == 0:
            loss = (all_image_features.sum() + all_text_features.sum()) * 0.0  # []
        else:
            image_loss = F.cross_entropy(logits_per_image, labels)  # []
            text_loss = F.cross_entropy(logits_per_text, labels)  # []
            loss = (image_loss + text_loss) / 2.0  # []

        if self.local_loss and _num_processes(accelerator) > 1:
            local_count = local_masks.sum()  # []
            global_count = all_masks.sum()  # []
            loss = _DistributedGlobalMean.apply(loss, local_count, global_count)  # []

        return loss


class SigLipLoss(nn.Module):
    """SigLIP sigmoid-based contrastive loss.

    Based on: https://arxiv.org/abs/2303.15343
    """

    def __init__(
        self,
        dist_impl: str | None = None,
    ) -> None:
        """Initialize SigLipLoss.

        Args:
            dist_impl: Distributed implementation. Only "gather" is implemented.
        """
        super().__init__()
        self.dist_impl = dist_impl or "gather"
        if self.dist_impl != "gather":
            raise NotImplementedError(f"SigLipLoss dist_impl={self.dist_impl!r} is not implemented; use 'gather'.")

    def get_ground_truth(
        self,
        device: torch.device,
        dtype: torch.dtype,
        num_logits: int,
        negative_only: bool = False,
        image_mask: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Create ground truth labels tensor.

        Args:
            device: Device for tensor.
            dtype: Data type for tensor.
            num_logits: Size of label matrix.
            negative_only: If True, no positive labels on diagonal.
            image_mask: Boolean mask for real image samples.
            text_mask: Boolean mask for real text samples.

        Returns:
            Labels tensor of shape (num_logits, num_logits).
        """
        labels = -torch.ones((num_logits, num_logits), device=device, dtype=dtype)

        if not negative_only:
            labels = 2 * torch.eye(num_logits, device=device, dtype=dtype) + labels

        if image_mask is not None and text_mask is not None:
            if image_mask.shape[0] != num_logits:
                if image_mask.shape[0] > num_logits:
                    image_mask = image_mask[:num_logits]
                else:
                    pad_mask = torch.zeros(num_logits - image_mask.shape[0], dtype=torch.bool, device=device)
                    image_mask = torch.cat([image_mask, pad_mask])

            if text_mask.shape[0] != num_logits:
                if text_mask.shape[0] > num_logits:
                    text_mask = text_mask[:num_logits]
                else:
                    pad_mask = torch.zeros(num_logits - text_mask.shape[0], dtype=torch.bool, device=device)
                    text_mask = torch.cat([text_mask, pad_mask])

            valid_mask = image_mask.unsqueeze(1) & text_mask.unsqueeze(0)
            labels = labels * valid_mask.to(dtype)

        return labels

    def get_logits(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calculate logits between image and text features.

        Args:
            image_features: Image features.
            text_features: Text features.
            logit_scale: Scale factor.
            logit_bias: Optional bias.

        Returns:
            Logits tensor.
        """
        image_features = F.normalize(image_features, dim=1)
        text_features = F.normalize(text_features, dim=1)

        logits = logit_scale * image_features @ text_features.T

        if logit_bias is not None:
            logits += logit_bias

        return logits

    def _loss(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor | None = None,
        negative_only: bool = False,
        image_mask: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute sigmoid loss with padding support.

        Args:
            image_features: Image features.
            text_features: Text features.
            logit_scale: Scale factor.
            logit_bias: Optional bias.
            negative_only: If True, only compute loss for negative pairs.
            image_mask: Boolean mask for real image samples.
            text_mask: Boolean mask for real text samples.

        Returns:
            Loss tensor.
        """
        if image_mask is None:
            image_mask = torch.ones(image_features.shape[0], dtype=torch.bool, device=image_features.device)
        if text_mask is None:
            text_mask = torch.ones(text_features.shape[0], dtype=torch.bool, device=text_features.device)

        num_valid_images = image_mask.sum()
        num_valid_texts = text_mask.sum()
        num_valid_samples = min(num_valid_images, num_valid_texts).clamp(min=1)

        if num_valid_images == 0 or num_valid_texts == 0:
            return (image_features.sum() + text_features.sum()) * 0.0  # []

        logits = self.get_logits(image_features, text_features, logit_scale, logit_bias)

        labels = self.get_ground_truth(
            image_features.device,
            image_features.dtype,
            image_features.shape[0],
            negative_only=negative_only,
            image_mask=image_mask,
            text_mask=text_mask,
        )

        valid_mask = image_mask.unsqueeze(1) & text_mask.unsqueeze(0)
        loss_per_sample = -F.logsigmoid(labels * logits)
        loss = (loss_per_sample * valid_mask.to(loss_per_sample.dtype)).sum() / num_valid_samples

        return loss

    def _local_loss_against_global_text(
        self,
        image_features: torch.Tensor,
        all_text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor | None,
        *,
        rank: int,
        max_batch_size: int,
        local_mask: torch.Tensor,
        all_text_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute local-image SigLIP loss against globally gathered text features."""
        if local_mask.sum() == 0 or all_text_mask.sum() == 0:
            return (image_features.sum() + all_text_features.sum()) * 0.0  # []

        image_features = F.normalize(image_features, dim=1)  # [B,D]
        all_text_features = F.normalize(all_text_features, dim=1)  # [A,D]
        logits = logit_scale * image_features @ all_text_features.T  # [B,A]
        if logit_bias is not None:
            logits = logits + logit_bias  # [B,A]

        labels = -torch.ones_like(logits)  # [B,A]
        row_indices = torch.arange(max_batch_size, device=image_features.device)  # [B]
        positive_cols = rank * max_batch_size + row_indices  # [B]
        valid_positive_mask = local_mask & (positive_cols < logits.shape[1])  # [B]
        labels[row_indices[valid_positive_mask], positive_cols[valid_positive_mask]] = 1.0

        valid_mask = local_mask.unsqueeze(1) & all_text_mask.unsqueeze(0)  # [B,A]
        loss_per_pair = -F.logsigmoid(labels * logits)  # [B,A]
        return (loss_per_pair * valid_mask.to(loss_per_pair.dtype)).sum() / local_mask.sum().clamp(min=1)  # []

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
        accelerator: Any,
    ) -> torch.Tensor:
        """Compute SigLIP loss.

        Args:
            image_features: Image features.
            text_features: Text features.
            logit_scale: Logit scale parameter.
            logit_bias: Logit bias parameter.
            accelerator: Accelerator object.

        Returns:
            SigLIP loss.
        """
        if _num_processes(accelerator) > 1 and dist.is_initialized():
            (
                all_image_features,
                all_text_features,
                all_masks,
                local_mask,
                max_batch_size,
            ) = gather_features(
                image_features,
                text_features,
                accelerator,
                local_loss=True,
                gather_with_grad=True,
            )

            rank = _process_index(accelerator)
            all_image_features = all_image_features.to(torch.float32)  # [A,D]
            all_text_features = all_text_features.to(torch.float32)  # [A,D]
            local_start = rank * max_batch_size
            local_end = local_start + max_batch_size
            local_image_features = all_image_features[local_start:local_end]  # [B,D]
            local_text_features = all_text_features[local_start:local_end]  # [B,D]
            logit_scale = logit_scale.to(torch.float32)  # []
            if logit_bias is not None:
                logit_bias = logit_bias.to(torch.float32)  # []

            loss_image = self._local_loss_against_global_text(
                local_image_features,
                all_text_features,
                logit_scale,
                logit_bias,
                rank=rank,
                max_batch_size=max_batch_size,
                local_mask=local_mask,
                all_text_mask=all_masks,
            )
            # The gathered validity mask is shared because image/text features
            # are padded as paired samples in gather_features.
            loss_text = self._local_loss_against_global_text(
                local_text_features,
                all_image_features,
                logit_scale,
                logit_bias,
                rank=rank,
                max_batch_size=max_batch_size,
                local_mask=local_mask,
                all_text_mask=all_masks,
            )
            loss = 0.5 * (loss_image + loss_text)  # []

            local_count = local_mask.sum()  # []
            global_count = all_masks.sum()  # []
            return _DistributedGlobalMean.apply(loss, local_count, global_count)  # []

        # Pad features
        local_batch_size = image_features.shape[0]
        if _num_processes(accelerator) > 1:
            all_batch_sizes = accelerator.gather(torch.tensor([local_batch_size], device=image_features.device))
            max_batch_size = all_batch_sizes.max().item()
        else:
            max_batch_size = local_batch_size

        image_mask = torch.arange(max_batch_size, device=image_features.device) < local_batch_size
        text_mask = image_mask.clone()

        if local_batch_size < max_batch_size:
            padding_size = max_batch_size - local_batch_size
            image_features = torch.cat(
                [
                    image_features,
                    torch.zeros(
                        (padding_size, image_features.shape[1]),
                        device=image_features.device,
                        dtype=image_features.dtype,
                    ),
                ],
                dim=0,
            )
            text_features = torch.cat(
                [
                    text_features,
                    torch.zeros(
                        (padding_size, text_features.shape[1]),
                        device=text_features.device,
                        dtype=text_features.dtype,
                    ),
                ],
                dim=0,
            )

        loss = self._loss(
            image_features,
            text_features,
            logit_scale,
            logit_bias,
            negative_only=False,
            image_mask=image_mask,
            text_mask=text_mask,
        )

        return loss

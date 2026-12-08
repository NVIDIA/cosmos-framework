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

"""Loss function implementations for tokenizer training.

This module provides:
    - LPIPSWithDiscriminator: Combined loss for tokenizer training
    - Perceptual losses: LPIPS, CLIP, Gram matrix
    - Image-text losses: SiglipDistilLoss, ClipLoss, SigLipLoss
    - DistributedAdapter: Adapter to replace HuggingFace Accelerate with imaginaire distributed utils
"""

import torch

from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import cat_with_bounded_inputs

# Use imaginaire's distributed utilities (handles uninitialized case gracefully)
from cosmos_framework.parallelism import context as dist_utils


class DistributedAdapter:
    """Adapter that mimics HuggingFace Accelerate's interface using imaginaire distributed utils.

    This allows the loss functions (which expect an accelerator parameter) to work
    with ImaginaireTrainer without requiring HuggingFace Accelerate.

    Usage:
        adapter = DistributedAdapter(device)
        loss, log = loss_fn(..., accelerator=adapter)
    """

    def __init__(self, device: torch.device | None = None) -> None:
        """Initialize the distributed adapter.

        Args:
            device: Device to use. If None, uses current cuda device.
        """
        self._device = device

    @property
    def device(self) -> torch.device:
        """Get the current device."""
        if self._device is not None:
            return self._device
        return torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")

    @property
    def num_processes(self) -> int:
        """Get the world size (number of processes)."""
        return dist_utils.get_world_size()

    @property
    def process_index(self) -> int:
        """Get the current process rank."""
        return dist_utils.get_rank()

    @property
    def is_main_process(self) -> bool:
        """Check if this is the main process (rank 0)."""
        return dist_utils.is_rank0()

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather tensors from all processes.

        Args:
            tensor: Tensor to gather.

        Returns:
            Concatenated tensor from all processes.
        """
        if self.num_processes == 1:
            return tensor

        # Use imaginaire's all_gather_tensor
        gathered = dist_utils.all_gather_tensor(tensor)
        return cat_with_bounded_inputs(gathered, dim=0)

    def wait_for_everyone(self) -> None:
        """Synchronize all processes."""
        dist_utils.barrier()


from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.image_text_loss import (
    ClipLoss,
    SiglipDistilLoss,
    SigLipLoss,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals import (
    LPIPS,
    GramMatrixLoss,
    I3DVideoFeatureLoss,
    load_clip_vision_model_with_activations,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
    LPIPSWithDiscriminator,
)

__all__ = [
    # Distributed adapter (for ImaginaireTrainer compatibility)
    "DistributedAdapter",
    # Main loss classes
    "LPIPSWithDiscriminator",
    # Perceptual losses
    "LPIPS",
    "load_clip_vision_model_with_activations",
    "GramMatrixLoss",
    "I3DVideoFeatureLoss",
    # Image-text losses
    "SiglipDistilLoss",
    "ClipLoss",
    "SigLipLoss",
]

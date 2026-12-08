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

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from cosmos_framework.configs.base.defaults.experimental.llm import LLMPretrainModelConfig
from cosmos_framework.trainer.pipelines.base import PipelineBase


class LLMPretrainModel(PipelineBase):
    """Imaginaire wrapper around a HuggingFace causal LM for pretraining.

    The ``config`` attribute is an ``LLMPretrainModelConfig`` instance that
    controls the model architecture, precision, and parallelism settings.

    Lifecycle (mirrors OmniMoTModel):
        1. ``set_precision`` — resolve dtype.
        2. ``set_up_parallelism`` — build ParallelDims + device meshes.
        3. ``set_up_model`` → ``build_net`` — build, shard, materialise, init.
        4. ``init_optimizer_scheduler`` — create optimizer + scheduler.
        5. ``training_step`` — forward + loss, called every iteration.
    """

    config: LLMPretrainModelConfig
    net: nn.Module
    net_ema: nn.Module
    net_ema_worker: Any
    ema_exp_coefficient: float | None

    def __init__(self, config: LLMPretrainModelConfig | dict[str, Any] | None = None, **kwargs: Any) -> None:
        del kwargs
        from cosmos_framework.runtime.manifests.llm import initialize_llm_pretrain

        initialize_llm_pretrain(self, config)

    def set_up_components(self) -> None:
        """Hook for subclass-owned components needed before model construction."""

    def set_up_post_model(self) -> None:
        """Hook for subclass-owned components that require ``self.net``."""

    def on_meta_net_built(self, net: nn.Module) -> None:
        del net

    @property
    def dp_world_size(self) -> int:
        """Data-parallel world size (dp_shard x dp_replicate)."""
        if self._parallel_dims is not None:
            return self._parallel_dims.dp_shard * self._parallel_dims.dp_replicate
        return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    def register_training_buffers(self, net: nn.Module) -> None:
        # Cumulative count of tokens seen globally across training. Registered
        # as a persistent buffer on ``net`` so it's checkpointed with the model
        # state and resumes correctly. Scalar → FSDP2 replicates, not shards.
        net.register_buffer(
            "accum_token_counter",
            torch.tensor(0, dtype=torch.int64, device="cuda"),  # []
            persistent=True,
        )

    def is_image_batch(self, data_batch: dict) -> bool:
        """Required by GradClip callback. LLM has no image/video distinction."""
        return False

    @property
    def token_counter(self) -> int:
        """Cumulative number of tokens seen globally across training.

        Parallel to VFM's ``sample_counter`` but token-granular. Read by
        ``iter_speed`` / wandb logging callbacks as an x-axis for training
        curves that are comparable across different batch sizes.
        """
        return int(self.net.accum_token_counter.item())

    # ------------------------------------------------------------------
    # Inference / Validation
    # ------------------------------------------------------------------

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.net(*args, **kwargs)

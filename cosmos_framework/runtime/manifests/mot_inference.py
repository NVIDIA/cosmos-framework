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

"""Compose inference instances of the canonical MoT pipeline and executor.

The shared pipeline constructor owns resource loading and adopts the sole
parameter object tree. Composition uses only inference values, without
resolving a training recipe or Trainer.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from cosmos_framework.contracts.inference import (
    InferencePipelineConstruction,
    LoadedPipelineComponents,
)
from cosmos_framework.contracts.tokenizer import VideoTokenizerPort
from cosmos_framework.inference.config.execution import InferenceExecutionConfig

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor


def build_mot_inference_executor(
    network: torch.nn.Module,
    video_tokenizer: VideoTokenizerPort,
    text_tokenizer: Any,
    snapshot: Any,
    *,
    config: Any | None = None,
) -> MoTPipelineExecutor:
    """Compose the shared executor from already-loaded components, preserving their identity."""
    return build_mot_executor_from_hf(
        snapshot,
        component_loader=lambda _: LoadedPipelineComponents(network, video_tokenizer, text_tokenizer, snapshot),
        config=config,
        dtype=getattr(network, "inference_dtype", next(network.parameters()).dtype),
    )


def build_mot_executor_from_hf(
    snapshot: Any,
    *,
    component_loader: Callable[[Any], LoadedPipelineComponents],
    config: Any | None = None,
    dtype: torch.dtype | None = None,
) -> MoTPipelineExecutor:
    """Select HF loading in the common pipeline constructor, then bind its executor."""
    from cosmos_framework.inference.loading.mot import _pipeline_config_from_snapshot
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

    pipeline_config = config or _pipeline_config_from_snapshot(snapshot, dtype=dtype)
    pipeline = MoTPipeline(InferencePipelineConstruction(pipeline_config, component_loader))
    return MoTPipelineExecutor(pipeline, InferenceExecutionConfig())

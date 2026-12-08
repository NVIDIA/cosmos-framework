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

"""Existing experimental LLM configuration declarations and coercion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMParallelismConfig:
    """Parallelism settings shared by LLM-style models."""

    data_parallel_shard_degree: int = 1
    use_activation_checkpointing: bool = False
    use_torch_compile: bool = False


@dataclass
class LLMEmaConfig:
    """EMA config placeholder for trainer/callback compatibility."""

    enabled: bool = False
    rate: float = 0.1
    iteration_shift: int = 0
    decay_type: str = "power"
    fixed_decay: float = 0.9999


@dataclass
class LLMBaseModelConfig:
    """Common config fields for LLM-backed Imaginaire models."""

    sdpa_kernel_backends: list[str] | None = None
    precision: str = "bfloat16"
    parallelism: LLMParallelismConfig = field(default_factory=LLMParallelismConfig)
    ema: LLMEmaConfig = field(default_factory=LLMEmaConfig)


def coerce_llm_base_config_parts(
    config: dict[str, Any],
    parallelism_cls: type[LLMParallelismConfig] = LLMParallelismConfig,
    ema_cls: type[LLMEmaConfig] = LLMEmaConfig,
) -> tuple[dict[str, Any], LLMParallelismConfig | Any, LLMEmaConfig | Any]:
    """Pop and instantiate common nested config objects from a Hydra dict."""
    mutable_config = dict(config)
    parallelism = mutable_config.pop("parallelism", {})
    if isinstance(parallelism, dict):
        parallelism = parallelism_cls(**parallelism)
    ema = mutable_config.pop("ema", {})
    if isinstance(ema, dict):
        ema = ema_cls(**ema)
    return mutable_config, parallelism, ema


# ---------------------------------------------------------------------------
# Model config dataclass
# ---------------------------------------------------------------------------


ParallelismConfig = LLMParallelismConfig


EmaConfig = LLMEmaConfig


@dataclass
class LLMPretrainModelConfig(LLMBaseModelConfig):
    """Configuration for ``LLMPretrainModel``.

    Attributes:
        model_key: Which model family to load (``"qwen3"``, ``"deepseekv3"``,
            ``"gptoss"``, or ``"gemma4"``).
        config_path: Path to a JSON file with the HF model config,
            or ``None`` to use the model family's default config.
        hf_config_overrides: Extra keyword overrides applied to the HF-style
            architecture config before model construction.
        sdpa_kernel_backends: Optional process-wide PyTorch SDPA backend allow-list.
            When set to values such as ``["cudnn"]``, all other PyTorch SDPA
            kernels are disabled before model construction so ``attn_implementation="sdpa"``
            must use that backend or fail.
        precision: Dtype string (``"bfloat16"``, ``"float16"``, ``"float32"``).
        max_seq_len: Maximum sequence length.  Validated against incoming
            ``input_ids`` at the start of training; does not configure the
            model's position encoding — set that in the architecture config.
        parallelism: Distributed-training knobs.
        ema: EMA settings — disabled by default for LLM pretraining.
    """

    model_key: str = "qwen3"
    config_path: str | None = None
    hf_config_overrides: dict[str, Any] = field(default_factory=dict)
    max_seq_len: int = 2048


def _coerce_llm_pretrain_config(config: LLMPretrainModelConfig | dict[str, Any] | None) -> LLMPretrainModelConfig:
    """Coerce Hydra/LazyCall dict config into ``LLMPretrainModelConfig``."""
    if config is None:
        return LLMPretrainModelConfig()
    if not isinstance(config, dict):
        return config

    cfg, parallelism, ema = coerce_llm_base_config_parts(config)
    return LLMPretrainModelConfig(**cfg, parallelism=parallelism, ema=ema)

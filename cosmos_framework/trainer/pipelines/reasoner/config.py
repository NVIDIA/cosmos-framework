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

from typing import Literal

import attrs
from omegaconf import DictConfig, OmegaConf

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.ema import EMAConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.base.defaults.reasoner_policy import (
    LBLConfig,
    PolicyConfig,
    VLMFreezeConfig,
)
from cosmos_framework.configs.base.defaults.sound_understanding import SoundUnderstandingConfig


# Preserve the original recipe fields and initialize the pipeline through its config.
@attrs.define(slots=False)
class ReasonerPipelineConfig:
    """
    Configuration owned by the reasoner pipeline.

    The existing ``VLMModelConfig`` fields and defaults are retained so ``model.config.*``
    recipe overrides keep their meaning. Objective fields on that surface supply defaults
    to the separate ReasonerExecutorConfig; the executor receives an independent projection,
    not this complete config.
    """

    # Training infrastructure: parallelism mesh, torch.compile, activation
    # checkpointing, and FSDP / dtype precision. Consumed by VLMModel at
    # construction time.
    parallelism: ParallelismConfig = attrs.field(factory=ParallelismConfig)
    compile: CompileConfig = attrs.field(factory=CompileConfig)
    activation_checkpointing: ActivationCheckpointingConfig = attrs.field(factory=ActivationCheckpointingConfig)
    precision: str = "bfloat16"

    policy: PolicyConfig = attrs.field(factory=PolicyConfig)

    # MoE load-balancing auxiliary loss (Qwen3-VL-MoE only), disabled by default.
    lbl: LBLConfig = attrs.field(factory=LBLConfig)

    # Optional audio inputs for standalone Reasoner CE/SFT, disabled by default.
    sound_und: bool = False
    sound_und_config: SoundUnderstandingConfig = attrs.field(factory=SoundUnderstandingConfig)
    # Applied at model construction, before the optimizer is built.
    freeze: VLMFreezeConfig = attrs.field(factory=VLMFreezeConfig)
    ema: EMAConfig = attrs.field(factory=lambda: EMAConfig(enabled=False))

    # Force deterministic kernels in Flash-Attention init (slower; required for
    # parity bit-exactness). VLM-only knob — consumed by VLMModel.__init__ via
    # init_flash_attn_meta.
    deterministic: bool = False


@attrs.define(slots=False)
class ReasonerExecutorPolicyConfig:
    """The ``PolicyConfig`` objective fields consumed by the reasoner executor."""

    use_weighted_ce: bool = False
    # Controls the interpolation between per-token (0) and per-sample (1) loss:
    #   exponent=1 -> per-sample loss: every sample contributes equally to the global loss
    #   exponent=0 -> per-token loss: every token contributes equally to the global loss
    #   0 < exponent < 1 -> interpolation; e.g. exponent=0.5 gives square-root per-token loss (Qwen3-VL)
    weighted_ce_exponent: float = 1.0
    # Opt-in objective change: normalize CE once over the full gradient-accumulation window
    # instead of averaging independently normalized microbatch ratios.
    normalize_weighted_ce_over_accumulation_window: bool = False


@attrs.define(slots=False)
class ReasonerExecutorConfig:
    """Training settings consumed by the reasoner executor, without model construction settings.

    Shared policy/lbl settings default to their ``model.config`` fields.
    Executor-only settings keep their own defaults.
    """

    policy: ReasonerExecutorPolicyConfig = attrs.field(factory=ReasonerExecutorPolicyConfig)
    # Auxiliary terms can follow the exposure weighting of CE, or the historical microbatch mean.
    auxiliary_weighting: Literal["microbatch_mean", "objective_weight"] = "microbatch_mean"
    lbl: LBLConfig = attrs.field(factory=LBLConfig)


def make_executor_config() -> DictConfig:
    """Preserve model.* defaults while allowing independent executor.config.* overrides."""
    config = OmegaConf.structured(ReasonerExecutorConfig(), flags={"allow_objects": True})

    def link_fields(node: DictConfig, path: str) -> None:
        # Link individual settings, not whole nested configs: a Hydra override
        # of executor.config.lbl.coeff must not follow an alias into model.config.
        for name in node:
            value = node[name]
            source = path + "." + str(name)
            if isinstance(value, DictConfig):
                link_fields(value, source)
            else:
                node[name] = "${" + source + "}"

    for shared_section in ("policy", "lbl"):
        link_fields(config[shared_section], "model.config." + shared_section)
    return config

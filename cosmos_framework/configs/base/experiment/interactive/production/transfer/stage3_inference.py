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

"""Scoped config entry point for direct-resize Stage 3 Transfer SF-DMD inference.

The normal Cosmos3 inference CLI loads the selected Stage 3 checkpoint's EMA
weights. Inference mode skips the training teacher, fake-score network, and
Stage 2 initializer while retaining the trained sampler and causal attention
policy. The inference default uses unbounded history without attention sinks.
"""

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.base.experiment.interactive.config import (
    make_config as make_interactive_config,
)


def make_config() -> Config:
    """Register Stage 3 with full-history inference defaults and CLI overrides."""
    config = make_interactive_config(
        experiment_module="cosmos_framework.configs.base.experiment.interactive.production.transfer.stage3_sfdmd"
    )
    ConfigStore.instance().store(
        group="transfer_stage3_inference",
        name="full_history",
        package="_global_",
        node={"model": {"config": {"kv_cache_inference_size": None, "attention_sink_size": 0}}},
    )
    # Apply after the experiment's training defaults (window 51, sink 1).
    # Explicit scalar CLI overrides are applied after both config groups.
    config.defaults.append({"transfer_stage3_inference": "full_history"})
    return config

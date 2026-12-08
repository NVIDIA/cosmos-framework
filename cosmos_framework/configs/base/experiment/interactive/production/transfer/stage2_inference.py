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

"""Scoped config entry point for direct-resize Stage 2 Transfer TF-dCM inference.

The normal Cosmos3 inference CLI loads the selected Stage 2 checkpoint's EMA
weights and skips constructing the frozen training teacher in inference mode.
Keep the trained causal replay policy and fixed-step sampler unchanged.
"""

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.base.experiment.interactive.config import (
    make_config as make_interactive_config,
)


def make_config() -> Config:
    """Register the Stage 2 recipe for the native checkpoint loader."""
    return make_interactive_config(
        experiment_module="cosmos_framework.configs.base.experiment.interactive.production.transfer.stage2_tfdcm"
    )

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

"""Historical registration using shared unregistered simulation builders."""

import importlib

from hydra.core.config_store import ConfigStore

import cosmos_framework.configs.base.experiment.interactive.shared.transfer_stage3_profiles as _builders

# The public module keeps only the names its registration uses; the other aliases serve the internal registry.
_builders = importlib.reload(_builders)
EXPERIMENT_NAME = _builders.EXPERIMENT_NAME
make_transfer_self_forcing_dmd_experiment = _builders.make_transfer_self_forcing_dmd_experiment

from cosmos_framework.configs.base.experiment.interactive.experiment.causal_distill import (
    self_forcing_dmd_transfer as _legacy_sf,  # noqa: F401
)
from cosmos_framework.configs.base.experiment.interactive.production.transfer import (
    stage1_tf as _legacy_stage1,  # noqa: F401
)
from cosmos_framework.configs.base.experiment.interactive.production.transfer import (
    stage2_tfdcm as _legacy_stage2,  # noqa: F401
)

causal_8b_sf_dmd_transfer_480p_direct_resize_caption_mix_from_stage2_iter2250 = (
    make_transfer_self_forcing_dmd_experiment()
)
ConfigStore.instance().store(
    group="experiment",
    package="_global_",
    name=EXPERIMENT_NAME,
    node=causal_8b_sf_dmd_transfer_480p_direct_resize_caption_mix_from_stage2_iter2250,
)

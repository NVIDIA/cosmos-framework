# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Stage-1 Transfer teacher forcing initialized from the corrected bidirectional teacher."""

# Preserve historical registry side effects for this existing scoped entry.
from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.interactive.experiment.causal.teacher_forcing_transfer import (
    _make_experiment as _make_experiment,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    _RESOLUTION_CONFIGS as _RESOLUTION_CONFIGS,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    STAGE1_EXPERIMENT_NAME as EXPERIMENT_NAME,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    TEACHER_CHECKPOINT as TEACHER_CHECKPOINT,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    make_transfer_teacher_forcing_experiment as make_transfer_teacher_forcing_experiment,
)

causal_8b_tf_transfer_480p_direct_resize_caption_mix = make_transfer_teacher_forcing_experiment()
ConfigStore.instance().store(
    group="experiment",
    package="_global_",
    name=EXPERIMENT_NAME,
    node=causal_8b_tf_transfer_480p_direct_resize_caption_mix,
)

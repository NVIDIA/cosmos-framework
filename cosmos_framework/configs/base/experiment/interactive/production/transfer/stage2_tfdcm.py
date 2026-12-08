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

"""Stage-2 Transfer TF-dCM with aligned resizing and the corrected Stage-1 teacher."""

# Preserve historical registry side effects for this existing scoped entry.
from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.interactive.experiment.causal_distill.teacher_forcing_dcm_transfer import (
    make_transfer_tf_dcm_experiment as make_transfer_tf_dcm_experiment,
)
from cosmos_framework.configs.base.experiment.interactive.production.transfer.stage1_tf import (
    make_transfer_teacher_forcing_experiment as make_transfer_teacher_forcing_experiment,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    _STAGE1_CHECKPOINT_KEY as _STAGE1_CHECKPOINT_KEY,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    STAGE1_CHECKPOINT as STAGE1_CHECKPOINT,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    STAGE2_EXPERIMENT_NAME as EXPERIMENT_NAME,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    make_transfer_teacher_forcing_dcm_experiment as make_transfer_teacher_forcing_dcm_experiment,
)

causal_8b_tf_dcm_transfer_480p_direct_resize_caption_mix_from_stage1_iter6000 = (
    make_transfer_teacher_forcing_dcm_experiment()
)
ConfigStore.instance().store(
    group="experiment",
    package="_global_",
    name=EXPERIMENT_NAME,
    node=causal_8b_tf_dcm_transfer_480p_direct_resize_caption_mix_from_stage1_iter6000,
)

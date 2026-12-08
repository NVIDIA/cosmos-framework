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

"""Historical registry for the shared causal Transfer TF-dCM recipes."""

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.interactive.shared.transfer_distillation import (
    _TF_DCM_FIXED_STEP_SAMPLER_CONFIG as _TF_DCM_FIXED_STEP_SAMPLER_CONFIG,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_distillation import (
    _TF_DCM_OPTIMIZER_KEYS as _TF_DCM_OPTIMIZER_KEYS,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_distillation import (
    _TF_DCM_TEACHER_NEGATIVE_PROMPT as _TF_DCM_TEACHER_NEGATIVE_PROMPT,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_distillation import (
    _replace_default as _replace_default,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_distillation import (
    make_transfer_tf_dcm_experiment as make_transfer_tf_dcm_experiment,
)

# Historical internal experiments; the public stages compose on the shared transfer profiles.

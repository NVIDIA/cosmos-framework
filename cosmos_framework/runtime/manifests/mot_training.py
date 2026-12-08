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


from cosmos_framework.model.common.modeling_utils import has_noisy_tokens as has_noisy_tokens
from cosmos_framework.model.common.moe import (
    _iter_generation_moe_blocks,
)
from cosmos_framework.model.common.moe import (
    uses_aux_loss_free_load_balancing as uses_aux_loss_free_load_balancing,
)
from cosmos_framework.model.common.moe import (
    uses_ema_router_bias as uses_ema_router_bias,
)
from cosmos_framework.model.mot.modality_activity import (
    ParameterActivityRequirement as ParameterActivityRequirement,
)
from cosmos_framework.model.mot.modality_activity import (
    collect_modality_parameter_activity as collect_modality_parameter_activity,
)
from cosmos_framework.model.mot.modality_activity import (
    packed_modality_activity as packed_modality_activity,
)
from cosmos_framework.trainer.optimization.moe_controller import build_moe_controller_callbacks

(
    update_expert_biases,
    update_router_biases,
    sync_expert_biases_to_ema,
    sync_router_biases_to_ema,
) = build_moe_controller_callbacks(_iter_generation_moe_blocks)

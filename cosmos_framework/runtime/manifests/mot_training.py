# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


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

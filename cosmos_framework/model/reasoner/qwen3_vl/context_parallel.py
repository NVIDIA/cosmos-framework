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

"""Context-parallel binding of a native dense or MoE Qwen3-VL conditional-generation model."""

import torch.nn as nn

from cosmos_framework.model.reasoner.parallel_spec import ContextParallelModelSpec


def qwen3_vl_context_parallel_spec(
    net: nn.Module,
    *,
    fused_ce_enabled: bool = False,
    external_objective: bool = False,
    keep_full_inputs: bool = False,
) -> ContextParallelModelSpec:
    """Bind a native Qwen3-VL's decoder and attention modules for ``apply_cp``.

    ``net`` is the conditional-generation module. Its backbone ``net.model`` fuses vision into the decoder
    inputs before the CP slice, unless ``keep_full_inputs`` keeps the full inputs until decoder entry for a
    fusion the backbone does not perform (audio placeholders). Exactly one objective consumes the shard-local
    outputs: the native fused weighted CE, or an objective the caller computes from them; ``apply_cp`` refuses
    any other combination.
    """
    backbone = getattr(net, "model", None)
    decoder = getattr(backbone, "language_model", None)
    layers = getattr(decoder, "layers", None)
    if not isinstance(backbone, nn.Module) or not isinstance(decoder, nn.Module) or layers is None:
        raise TypeError(f"native Qwen3-VL {type(net).__name__} exposes no model.language_model.layers")
    return ContextParallelModelSpec(
        decoder=decoder,
        attention_modules=tuple(layer.self_attn for layer in layers),
        text_config=net.config.text_config,
        fused_ce_enabled=fused_ce_enabled,
        position_axes=3,
        require_default_rope=True,
        keep_full_inputs=keep_full_inputs,
        fusion_module=None if keep_full_inputs else backbone,
        external_objective=external_objective,
    )

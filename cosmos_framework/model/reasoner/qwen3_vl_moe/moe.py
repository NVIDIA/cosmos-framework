# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import MoEExperts
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import (
    _run_experts_grouped_mm as _run_experts_grouped_mm,
)


class Qwen3VLMoeTextExpertsGroupedMm(native.NativeMoEExperts):
    """Legacy Qwen entry point for the shared native grouped-MM implementation.

    Keep the config-based constructor and parameter names for existing callers.
    The inherited forward and reorder methods also support binding to HF expert instances.
    """

    def __init__(self, config: Qwen3VLMoeTextConfig, top_k: int | None = None) -> None:
        selected_top_k = config.num_experts_per_tok if top_k is None else top_k
        assert 1 <= selected_top_k <= config.num_experts, (
            f"top_k must be in [1, {config.num_experts}], got {selected_top_k}."
        )
        super().__init__(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            selected_top_k,
            config.hidden_act,
        )


def create_text_experts(config: Qwen3VLMoeTextConfig, top_k: int | None = None) -> MoEExperts:
    # Construction never queries the GPU: training builds the same experts on any device. The published
    # inference loader can override the backend (inference/loading/mot.py:load_mot_network).
    backend_config = MoEBackendConfig(
        backend=getattr(config, "moe_backend", "native"), precision=getattr(config, "moe_precision", "bf16")
    )
    return MoEExperts(
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        num_experts=config.num_experts,
        top_k=config.num_experts_per_tok if top_k is None else top_k,
        activation=config.hidden_act,
        backend_config=backend_config,
    )

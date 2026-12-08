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

import torch
from torch import nn

from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.model.common.load_balancing_stats import LBLConfig, LBLMetadata
from cosmos_framework.model.mot.sequence_pack import SequencePack
from cosmos_framework.model.mot.unified_mot import (
    LayerTypes,
    Qwen3VLMoeMoTConfig,
    _copy_und_param_into_gen,
    _impl_forward,
    _impl_init,
    _impl_reasoner_forward,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    AuxLossFreeLoadBalancingConfig,
    CosineRouterConfig,
    Qwen3VLMoePreTrainedModel,
    Qwen3VLMoeVisionModel,
)


class Qwen3VLMoeTextModel(Qwen3VLMoePreTrainedModel):
    """
    Qwen3VL text model for MoT with MoE MLPs.
    This is a wrapper around the _impl_* helpers defined above,
    specialized for MoE models.
    """

    def __init__(
        self,
        config: Qwen3VLMoeTextConfig,
        *,
        qk_norm_for_text: bool,
        qk_norm_for_diffusion: bool,
        use_und_k_norm_for_gen: bool,
        gen_noisy_gating: bool = False,
        gen_cosine_router_config: CosineRouterConfig | None = None,
        gen_aux_loss_free_load_balancing_config: AuxLossFreeLoadBalancingConfig | None = None,
        lbl_config: LBLConfig | None = None,
        gen_moe_shared_expert: bool = False,
        gen_moe_shared_expert_intermediate_scale: int = 1,
        gen_moe_top_k: int | None = None,
        include_gen_pathway: bool = True,
        gen_num_key_value_heads: int | None = None,
        gen_kv_delta_rank: int | None = None,
        gen_kv_delta_lambda: float = 1.0,
    ) -> None:
        super().__init__(config)
        _impl_init(
            self,
            config=config,
            layer_types=LayerTypes("qwen3_vl_moe"),
            qk_norm_for_text=qk_norm_for_text,
            qk_norm_for_diffusion=qk_norm_for_diffusion,
            use_und_k_norm_for_gen=use_und_k_norm_for_gen,
            gen_noisy_gating=gen_noisy_gating,
            gen_cosine_router_config=gen_cosine_router_config,
            gen_aux_loss_free_load_balancing_config=gen_aux_loss_free_load_balancing_config,
            lbl_config=lbl_config,
            gen_moe_shared_expert=gen_moe_shared_expert,
            gen_moe_shared_expert_intermediate_scale=gen_moe_shared_expert_intermediate_scale,
            gen_moe_top_k=gen_moe_top_k,
            include_gen_pathway=include_gen_pathway,
            gen_num_key_value_heads=gen_num_key_value_heads,
            gen_kv_delta_rank=gen_kv_delta_rank,
            gen_kv_delta_lambda=gen_kv_delta_lambda,
        )

    def forward(self, *args, **kwargs):
        return _impl_forward(self, *args, **kwargs)

    def reasoner_forward(self, *args, **kwargs) -> torch.Tensor:
        return _impl_reasoner_forward(self, *args, **kwargs)


class Qwen3VLMoeTextForCausalLM(Qwen3VLMoePreTrainedModel):
    """
    Qwen3VL text causal language model for MoT with MoE on the generation pathway.
    This variant is used for MoE MLP models.
    """

    # lm_head.weight is tied to model.embed_tokens.weight
    _tied_weights_keys: list[str] = ["lm_head.weight"]

    def __init__(
        self,
        config: Qwen3VLMoeMoTConfig,
        *,
        lbl_config: LBLConfig | None = None,
    ) -> None:
        super().__init__(config.full_config)

        text_config = config.text_config
        self.model = Qwen3VLMoeTextModel(
            text_config,
            qk_norm_for_text=config.qk_norm_for_text,
            qk_norm_for_diffusion=config.qk_norm_for_diffusion,
            use_und_k_norm_for_gen=getattr(config, "use_und_k_norm_for_gen", False),
            include_gen_pathway=getattr(config, "include_gen_pathway", True),
            gen_num_key_value_heads=getattr(config, "gen_num_key_value_heads", None),
            gen_kv_delta_rank=getattr(config, "gen_kv_delta_rank", None),
            gen_kv_delta_lambda=getattr(config, "gen_kv_delta_lambda", 1.0),
            gen_noisy_gating=config.gen_noisy_gating,
            gen_cosine_router_config=getattr(config, "gen_cosine_router_config", None),
            gen_aux_loss_free_load_balancing_config=config.gen_aux_loss_free_load_balancing_config,
            lbl_config=lbl_config,
            gen_moe_shared_expert=getattr(config, "gen_moe_shared_expert", False),
            gen_moe_shared_expert_intermediate_scale=getattr(
                config,
                "gen_moe_shared_expert_intermediate_scale",
                1,
            ),
            gen_moe_top_k=getattr(config, "gen_moe_top_k", None),
        )
        self.vocab_size = text_config.vocab_size
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)

        # The wrapper's ``vision_config`` property gates on
        # ``include_visual`` and materializes the HF vision config from
        # the JSON's vision sub-section, so this is just a gate + plug.
        vision_config = config.vision_config
        if vision_config is not None:
            self.visual = Qwen3VLMoeVisionModel._from_config(vision_config)

        # Initialize weights and apply final processing
        self.post_init()

    def init_moe(self) -> None:
        """Copy understanding-pathway weights into the generation-pathway parameters.

        See :meth:`Qwen3VLTextForCausalLM.init_moe` for the q_norm/k_norm
        Identity-tower handling shared with the dense variant.
        """
        state_dict = self.state_dict()
        for name, param in self.named_parameters():
            if "moe_gen" not in name:
                continue
            if name.endswith((".delta_a.weight", ".delta_b.weight")):
                # These factors belong to the generation pathway. DCP restores their checkpoint values.
                continue
            original_name = name.replace("_moe_gen", "").replace("_checkpoint_wrapped_module.", "")
            if original_name in state_dict:
                _copy_und_param_into_gen(self, name, param, state_dict[original_name])
            elif "gate_noise" in original_name:
                # Noisy-gating projection is gen-tower only (the und tower has no
                # gate_noise counterpart), so keep its zero-init rather than copy.
                pass
            elif "log_temperature" in original_name:
                # Cosine-router temperature is gen-tower only (the und tower has
                # no log_temperature counterpart), so keep its init value.
                pass
            elif "router_bias" in original_name:
                # Learned cosine-router de-sink bias is gen-tower only (the und tower
                # has no router_bias counterpart), so keep its zero-init.
                pass
            elif "shared_expert" in original_name:
                # Shared expert is gen-tower only with no und counterpart; keep its
                # init_weights values (random up-proj, zero down-proj).
                pass
            else:
                raise ValueError(f"Could not find {original_name} in state_dict for initialization of {name}")

    def get_input_embeddings(self) -> nn.Embedding:
        # See note on `Qwen3VLTextForCausalLM.get_input_embeddings`.
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def forward(
        self,
        pack: SequencePack,
        attention_mask,
        position_ids: torch.Tensor,
        natten_metadata_list: list | None = None,
        memory: MemoryState | None = None,
    ) -> tuple[SequencePack, dict[str, LBLMetadata]]:
        """Training forward pass — delegates to the MoE text model."""

        outputs = self.model(
            pack=pack,
            attention_mask=attention_mask,
            position_ids=position_ids,
            natten_metadata_list=natten_metadata_list,
            memory=memory,
        )

        return outputs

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
from cosmos_framework.model.common.load_balancing_stats import LBLMetadata
from cosmos_framework.model.mot.sequence_pack import SequencePack
from cosmos_framework.model.mot.unified_mot import (
    LayerTypes,
    Nemotron3DenseVLMoTConfig,
    _copy_und_param_into_gen,
    _impl_forward,
    _impl_init,
    _impl_reasoner_forward,
)
from cosmos_framework.model.reasoner.nemotron.configuration_nemotron_3_dense_vl import (
    Nemotron3DenseVLTextConfig,
)
from cosmos_framework.model.reasoner.nemotron.nemotron_3_dense_vl import (
    Nemotron3DenseVLPreTrainedModel,
)


class Nemotron3DenseVLTextModel(Nemotron3DenseVLPreTrainedModel):
    """
    Nemotron 3 Dense VL text model adapted for MoT training.
    This is a wrapper around the _impl_* helpers defined above,
    specialized for Nemotron 3 Dense VL models.
    """

    def __init__(
        self,
        config: Nemotron3DenseVLTextConfig,
        *,
        qk_norm_for_text: bool,
        qk_norm_for_diffusion: bool,
        use_und_k_norm_for_gen: bool,
        include_gen_pathway: bool = True,
        gen_num_key_value_heads: int | None = None,
    ):
        super().__init__(config)
        _impl_init(
            self,
            config=config,
            layer_types=LayerTypes("nemotron_dense"),
            qk_norm_for_text=qk_norm_for_text,
            qk_norm_for_diffusion=qk_norm_for_diffusion,
            use_und_k_norm_for_gen=use_und_k_norm_for_gen,
            include_gen_pathway=include_gen_pathway,
            gen_num_key_value_heads=gen_num_key_value_heads,
        )

    def forward(self, *args, **kwargs):
        return _impl_forward(self, *args, **kwargs)

    def reasoner_forward(self, *args, **kwargs) -> torch.Tensor:
        return _impl_reasoner_forward(self, *args, **kwargs)


class Nemotron3DenseVLTextForCausalLM(Nemotron3DenseVLPreTrainedModel):
    """Causal LM head on top of the Nemotron 3 Dense VL MoT text model."""

    _tied_weights_keys: list[str] = []

    def __init__(self, config: Nemotron3DenseVLMoTConfig) -> None:
        # Materialize a fresh HF ``Nemotron3DenseVLTextConfig`` from the
        # wrapper.  The wrapper folds MoT params + caller-supplied
        # overrides into the merge, so the live ``self.config`` carries
        # every field the decoder layers and the HF ``PreTrainedModel``
        # base class expect.  ``Nemotron3DenseVLTextModel`` and the
        # ``super().__init__`` ``PreTrainedModel`` base both consume the
        # text config — never the wrapper — keeping the HF
        # ``PretrainedConfig`` contract intact.
        super().__init__(config.full_config)

        text_config = config.text_config
        self.model = Nemotron3DenseVLTextModel(
            text_config,
            qk_norm_for_text=config.qk_norm_for_text,
            qk_norm_for_diffusion=config.qk_norm_for_diffusion,
            use_und_k_norm_for_gen=getattr(config, "use_und_k_norm_for_gen", False),
            include_gen_pathway=getattr(config, "include_gen_pathway", True),
            gen_num_key_value_heads=getattr(config, "gen_num_key_value_heads", None),
        )
        self.vocab_size = text_config.vocab_size
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)

        assert config.vision_config is None, "Nemotron 3 Dense VL has no vision config"

        self.post_init()

    def init_moe(self) -> None:
        """Copy understanding-pathway weights into the generation-pathway parameters."""
        state_dict = self.state_dict()
        for name, param in self.named_parameters():
            if "moe_gen" not in name:
                continue
            original_name = name.replace("_moe_gen", "").replace("_checkpoint_wrapped_module.", "")
            if original_name in state_dict:
                _copy_und_param_into_gen(self, name, param, state_dict[original_name])
            elif any(norm_key in original_name for norm_key in ("q_norm", "k_norm")):
                # qk_norm_for_text=False → q_norm/k_norm are nn.Identity() with no parameters;
                # the moe_gen counterpart (q_norm_moe_gen) is a real RMSNorm, so skip init here.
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
        return self.model(
            pack=pack,
            attention_mask=attention_mask,
            position_ids=position_ids,
            natten_metadata_list=natten_metadata_list,
            memory=memory,
        )

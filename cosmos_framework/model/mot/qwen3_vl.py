# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import torch
from torch import nn

from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.model.common.load_balancing_stats import LBLMetadata
from cosmos_framework.model.mot.complementary_kv import split_kv_delta_name
from cosmos_framework.model.mot.sequence_pack import SequencePack
from cosmos_framework.model.mot.unified_mot import (
    LayerTypes,
    Qwen3VLMoTConfig,
    _copy_und_param_into_gen,
    _impl_forward,
    _impl_init,
    _impl_reasoner_forward,
)
from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import (
    Qwen3VLPreTrainedModel,
    Qwen3VLVisionModel,
)


class Qwen3VLTextModel(Qwen3VLPreTrainedModel):
    """
    Qwen3VL text model for MoT with dense MLPs.
    This is a wrapper around the _impl_forward defined above,
    specialized for dense models.
    """

    def __init__(
        self,
        config: Qwen3VLTextConfig,
        *,
        qk_norm_for_text: bool,
        qk_norm_for_diffusion: bool,
        use_und_k_norm_for_gen: bool,
        include_gen_pathway: bool = True,
        gen_num_key_value_heads: int | None = None,
        gen_kv_delta_rank: int | None = None,
        gen_kv_delta_lambda: float = 1.0,
    ):
        super().__init__(config)
        _impl_init(
            self,
            config=config,
            layer_types=LayerTypes("qwen3_vl_dense"),
            qk_norm_for_text=qk_norm_for_text,
            qk_norm_for_diffusion=qk_norm_for_diffusion,
            use_und_k_norm_for_gen=use_und_k_norm_for_gen,
            include_gen_pathway=include_gen_pathway,
            gen_num_key_value_heads=gen_num_key_value_heads,
            gen_kv_delta_rank=gen_kv_delta_rank,
            gen_kv_delta_lambda=gen_kv_delta_lambda,
        )

    def forward(self, *args, **kwargs):
        return _impl_forward(self, *args, **kwargs)

    def reasoner_forward(self, *args, **kwargs) -> torch.Tensor:
        return _impl_reasoner_forward(self, *args, **kwargs)


class Qwen3VLTextForCausalLM(Qwen3VLPreTrainedModel):
    """
    Qwen3VL text causal language model for MoT.
    This variant is used for dense-only MLP models.
    """

    # lm_head.weight is tied to model.embed_tokens.weight
    _tied_weights_keys: list[str] = ["lm_head.weight"]

    def __init__(self, config: Qwen3VLMoTConfig):
        # Materialize a fresh HF ``Qwen3VLTextConfig`` from the wrapper.
        # The wrapper folds MoT params + caller-supplied overrides
        # (``tie_word_embeddings``, etc.) into the merge, so the live
        # ``self.config`` carries every field the decoder layers and
        # the HF base class expect.  ``Qwen3VLTextModel`` and the
        # ``super().__init__`` PreTrainedModel base both consume the
        # text config — never the wrapper — keeping the HF
        # PretrainedConfig contract intact.

        super().__init__(config.full_config)

        text_config = config.text_config
        self.model = Qwen3VLTextModel(
            text_config,
            qk_norm_for_text=config.qk_norm_for_text,
            qk_norm_for_diffusion=config.qk_norm_for_diffusion,
            use_und_k_norm_for_gen=getattr(config, "use_und_k_norm_for_gen", False),
            include_gen_pathway=getattr(config, "include_gen_pathway", True),
            gen_num_key_value_heads=getattr(config, "gen_num_key_value_heads", None),
            gen_kv_delta_rank=getattr(config, "gen_kv_delta_rank", None),
            gen_kv_delta_lambda=getattr(config, "gen_kv_delta_lambda", 1.0),
        )
        self.vocab_size = text_config.vocab_size
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)

        # The wrapper's ``vision_config`` property gates on
        # ``include_visual`` and materializes the HF vision config from
        # the JSON's vision sub-section, so this is just a gate + plug.
        vision_config = config.vision_config
        if vision_config is not None:
            self.visual = Qwen3VLVisionModel._from_config(vision_config)

        # Initialize weights and apply final processing
        self.post_init()

    def init_moe(self) -> None:
        """Copy understanding-pathway weights into the generation-pathway parameters.

        Iterates over every parameter whose name contains ``moe_gen`` (i.e.
        every gen-tower weight) and copies its und-tower counterpart in.
        ``q_norm`` / ``k_norm`` get a special-case skip: when
        ``qk_norm_for_text=False`` the und tower's q_norm/k_norm are
        ``nn.Identity()`` (no parameters), but the gen tower may still have
        real ``q_norm_moe_gen`` / ``k_norm_moe_gen`` RMSNorm modules — those
        keep their default ``ones`` init and we just skip the copy rather
        than raising.
        """
        state_dict = self.state_dict()
        for name, param in self.named_parameters():
            if "moe_gen" not in name:
                continue
            delta = split_kv_delta_name(name)
            if delta is not None:
                # Initialize from the full und GQA projection. DCP warm start will
                # replace this basis using the actual midtraining GQA checkpoint.
                weight_name = delta[0].replace("_moe_gen", "") + "weight"
                weight_name = weight_name.replace("_checkpoint_wrapped_module.", "")
                _copy_und_param_into_gen(self, name, param, state_dict[weight_name])
                continue
            original_name = name.replace("_moe_gen", "").replace("_checkpoint_wrapped_module.", "")
            if original_name in state_dict:
                _copy_und_param_into_gen(self, name, param, state_dict[original_name])
            else:
                raise ValueError(f"Could not find {original_name} in state_dict for initialization of {name}")

    def get_input_embeddings(self) -> nn.Embedding:
        # Explicit override matching upstream HF `Qwen3VLForCausalLM`.  We
        # could rely on `PreTrainedModel.get_input_embeddings`'s recursion
        # via `base_model_prefix="model"`, but defining the method here is
        # the canonical HF idiom and removes a hidden dependency on
        # `base_model_prefix` being correctly set.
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
        """Training forward pass — delegates to the dense text model."""
        outputs = self.model(
            pack=pack,
            attention_mask=attention_mask,
            position_ids=position_ids,
            natten_metadata_list=natten_metadata_list,
            memory=memory,
        )
        return outputs

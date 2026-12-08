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

"""Original native LLM meta-materialization weight initialization tests."""

from collections.abc import Callable

import pytest
import torch
import torch.nn as nn


def _assert_meta_init_resets_norms_and_rotary(
    model_cls: Callable[[object], nn.Module],
    config: object,
    norm_cls: type[nn.Module],
    rotary_cls: type[nn.Module],
) -> None:
    """Verify meta -> to_empty -> init_weights rewrites constructor-initialized tensors."""
    with torch.device("meta"):
        model = model_cls(config)

    model.to_empty(device="cpu")
    init_weights = getattr(model, "init_weights")
    init_weights()

    norm_weights = [
        weight
        for module in model.modules()
        if isinstance(module, norm_cls) and (weight := getattr(module, "weight", None)) is not None
    ]
    assert norm_weights
    for weight in norm_weights:
        assert torch.allclose(weight, torch.ones_like(weight))

    rotary_modules = [module for module in model.modules() if isinstance(module, rotary_cls)]
    assert rotary_modules
    for rotary_module in rotary_modules:
        inv_freq = getattr(rotary_module, "inv_freq")
        original_inv_freq = getattr(rotary_module, "original_inv_freq")
        assert inv_freq.device.type == "cpu"
        assert torch.isfinite(inv_freq).all()
        assert torch.allclose(inv_freq, original_inv_freq)

    if getattr(config, "tie_word_embeddings", False) and hasattr(model, "lm_head"):
        input_embeddings = getattr(model, "get_input_embeddings")()
        lm_head = getattr(model, "lm_head")
        assert lm_head.weight is input_embeddings.weight


@pytest.mark.L0
@pytest.mark.CPU
class TestMetaMaterializedWeightInit:
    """Backbone init must rewrite values lost by meta -> to_empty materialization."""

    def test_qwen3_norms_and_rotary_are_reset_after_to_empty(self) -> None:
        pytest.importorskip("transformers")
        from cosmos_framework.model.reasoner.llm.qwen3.configuration_qwen3 import Qwen3Config
        from cosmos_framework.model.reasoner.llm.qwen3.qwen3 import (
            Qwen3ForCausalLM,
            Qwen3RMSNorm,
            Qwen3RotaryEmbedding,
        )

        config = Qwen3Config(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=16,
            use_qk_norm=True,
            tie_word_embeddings=True,
        )
        _assert_meta_init_resets_norms_and_rotary(Qwen3ForCausalLM, config, Qwen3RMSNorm, Qwen3RotaryEmbedding)

    def test_deepseekv3_norms_and_rotary_are_reset_after_to_empty(self) -> None:
        pytest.importorskip("transformers")
        from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.configuration_deepseek_v3 import (
            DeepseekV3Config,
        )
        from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.deepseek_v3 import (
            DeepseekV3ForCausalLM,
            DeepseekV3RMSNorm,
            DeepseekV3RotaryEmbedding,
        )

        config = DeepseekV3Config(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            kv_lora_rank=4,
            q_lora_rank=None,
            qk_nope_head_dim=4,
            qk_rope_head_dim=2,
            v_head_dim=4,
            max_position_embeddings=16,
            tie_word_embeddings=True,
        )
        _assert_meta_init_resets_norms_and_rotary(
            DeepseekV3ForCausalLM, config, DeepseekV3RMSNorm, DeepseekV3RotaryEmbedding
        )

    def test_gptoss_norms_and_rotary_are_reset_after_to_empty(self) -> None:
        pytest.importorskip("transformers")
        from cosmos_framework.model.reasoner.llm.experimental.gptoss.configuration_gptoss import (
            GptOssConfig,
        )
        from cosmos_framework.model.reasoner.llm.experimental.gptoss.gptoss import GptOssForCausalLM
        from cosmos_framework.model.reasoner.llm.qwen3.qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

        config = GptOssConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=16,
            use_qk_norm=True,
        )
        _assert_meta_init_resets_norms_and_rotary(GptOssForCausalLM, config, Qwen3RMSNorm, Qwen3RotaryEmbedding)

    def test_gemma4_norms_and_rotary_are_reset_after_to_empty(self) -> None:
        pytest.importorskip("transformers")
        from cosmos_framework.model.reasoner.llm.experimental.gemma4.configuration_gemma4 import (
            Gemma4TextConfig,
        )
        from cosmos_framework.model.reasoner.llm.experimental.gemma4.gemma4 import (
            Gemma4ForCausalLM,
            Gemma4RMSNorm,
        )
        from cosmos_framework.model.reasoner.llm.qwen3.qwen3 import Qwen3RotaryEmbedding

        config = Gemma4TextConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=16,
        )
        _assert_meta_init_resets_norms_and_rotary(Gemma4ForCausalLM, config, Gemma4RMSNorm, Qwen3RotaryEmbedding)

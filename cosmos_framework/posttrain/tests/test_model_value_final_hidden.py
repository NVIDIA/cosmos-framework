# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The critic reads its values at the decoder's final norm: bit-for-bit the last of every layer's hidden states, which
a value forward therefore no longer requests."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.posttrain.model.value import DenseValueModel

transformers = pytest.importorskip("transformers")

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _qwen3() -> torch.nn.Module:
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    return transformers.Qwen3ForCausalLM(config)


def _qwen3_moe() -> torch.nn.Module:
    config = transformers.Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    return transformers.Qwen3MoeForCausalLM(config)


def _gpt2() -> torch.nn.Module:
    return transformers.GPT2LMHeadModel(transformers.GPT2Config(n_layer=2, n_head=2, n_embd=16, vocab_size=64))


@pytest.mark.parametrize("build", [_qwen3, _qwen3_moe, _gpt2], ids=["qwen3", "qwen3-moe", "gpt2-no-final-norm"])
def test_values_equal_the_last_hidden_state_head_bit_for_bit(build) -> None:
    torch.manual_seed(0)
    base = build().eval()
    model = DenseValueModel(base)
    with torch.no_grad():
        model.value_head.weight.normal_()
        model.value_head.bias.fill_(0.25)
    requested: list[object] = []
    forward = base.forward

    def recording(*args: object, **kwargs: object) -> object:
        requested.append(kwargs.get("output_hidden_states"))
        return forward(*args, **kwargs)

    base.forward = recording
    ids = torch.randint(0, 64, (1, 12))  # [1,L]
    with torch.no_grad():
        values = model(input_ids=ids)  # [1,L]
        base.forward = forward
        hidden = base(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[-1]  # [1,L,H]
        expected = model.value_head(hidden.float()).squeeze(-1)  # [1,L]
    assert torch.equal(values, expected)
    # A decoder with a final norm is read there; one without keeps the hidden-state request.
    has_norm = build is not _gpt2
    assert requested == ([None] if has_norm else [True])

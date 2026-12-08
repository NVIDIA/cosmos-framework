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

"""Tests for growing the generation tower's attention from GQA to more KV heads (e.g. MHA)."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter

from cosmos_framework.checkpoint.dcp import (
    CustomLoadPlanner,
    _expand_loaded_kv_heads,
    _swap_in_checkpoint_kv_head_shapes,
)
from cosmos_framework.model.mot.kv_head_expansion import repeat_kv_heads
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_und_gen_splits,
    get_gen_seq,
    get_und_seq,
)
from cosmos_framework.model.mot.unified_mot import LayerTypes, PackedAttentionMoT, Qwen3VLMoTConfig
from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

HIDDEN_SIZE = 32
HEAD_DIM = 8
NUM_HEADS = 4
from cosmos_framework.runtime.transforms.lora import LoraInjectedLinear, inject_lora_pre_fsdp

NUM_KV_HEADS = 2


def _text_config() -> Qwen3VLTextConfig:
    return Qwen3VLTextConfig(
        hidden_size=HIDDEN_SIZE,
        intermediate_size=64,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        num_hidden_layers=1,
    )


def _attention(gen_num_key_value_heads: int | None) -> PackedAttentionMoT:
    return PackedAttentionMoT(
        _text_config(),
        layer_idx=0,
        layer_types=LayerTypes("qwen3_vl_dense"),
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
        gen_num_key_value_heads=gen_num_key_value_heads,
    )


def _language_model(gen_num_key_value_heads: int | None) -> Qwen3VLTextForCausalLM:
    config = Qwen3VLMoTConfig(
        {
            "text_config": {
                "vocab_size": 64,
                "hidden_size": HIDDEN_SIZE,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": NUM_HEADS,
                "num_key_value_heads": NUM_KV_HEADS,
                "head_dim": HEAD_DIM,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
            }
        },
        gen_num_key_value_heads=gen_num_key_value_heads,
    )
    return Qwen3VLTextForCausalLM(config)


def _reference_full_attention(
    query: SequencePack,
    key: SequencePack,
    value: SequencePack,
    attention_mask: object,
    **kwargs: object,
) -> tuple[SequencePack, None]:
    """Non-causal attention of every token over the whole pack, with GQA head grouping."""
    del attention_mask, kwargs
    q = torch.cat([get_und_seq(query), get_gen_seq(query)])  # [N,H,D]
    k = torch.cat([get_und_seq(key), get_gen_seq(key)])  # [N,H_kv,D]
    v = torch.cat([get_und_seq(value), get_gen_seq(value)])  # [N,H_kv,D]
    n_rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(n_rep, dim=1)  # [N,H,D]
    v = v.repeat_interleave(n_rep, dim=1)  # [N,H,D]
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))  # [H,N,D]
    out = out.transpose(0, 1).flatten(1)  # [N,H*D]
    num_und = get_und_seq(query).shape[0]
    return from_und_gen_splits(out[:num_und], out[num_und:], query), None


def _pack(num_und: int, num_gen: int) -> SequencePack:
    """A single-sample pack of ``num_und`` und tokens followed by ``num_gen`` gen tokens."""
    num_tokens = num_und + num_gen
    return {
        "causal_seq": torch.randn(num_und, HIDDEN_SIZE),
        "full_only_seq": torch.randn(num_gen, HIDDEN_SIZE),
        "is_sharded": False,
        "sample_offsets": torch.tensor([0, num_tokens], dtype=torch.int32),  # [2]
        "max_sample_len": num_tokens,
        "max_causal_len": num_und,
        "max_full_len": num_gen,
        "_causal_indices": torch.arange(num_und),  # [N_und]
        "_full_indices": torch.arange(num_und, num_tokens),  # [N_gen]
        "_causal_seq_offsets": torch.tensor([0, num_und], dtype=torch.int32),  # [2]
        "_full_only_seq_offsets": torch.tensor([0, num_gen], dtype=torch.int32),  # [2]
        "_causal_sample_ids": torch.zeros(num_und, dtype=torch.long),  # [N_und]
        "_full_only_sample_ids": torch.zeros(num_gen, dtype=torch.long),  # [N_gen]
        "_num_causal_tokens": num_und,
        "_num_full_tokens": num_gen,
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_repeat_kv_heads_follows_gqa_grouping() -> None:
    weight = torch.arange(NUM_KV_HEADS * HEAD_DIM * 3, dtype=torch.float32).view(NUM_KV_HEADS * HEAD_DIM, 3)
    expanded = repeat_kv_heads(weight, HEAD_DIM, n_rep=2).view(2 * NUM_KV_HEADS, HEAD_DIM, 3)
    heads = weight.view(NUM_KV_HEADS, HEAD_DIM, 3)
    for new_head in range(2 * NUM_KV_HEADS):
        torch.testing.assert_close(expanded[new_head], heads[new_head // 2])


@pytest.mark.L0
@pytest.mark.CPU
def test_gen_mha_attention_with_repeated_heads_matches_gqa() -> None:
    torch.manual_seed(0)
    gqa = _attention(gen_num_key_value_heads=None)
    mha = _attention(gen_num_key_value_heads=NUM_HEADS)
    assert mha.k_proj_moe_gen.weight.shape == (NUM_HEADS * HEAD_DIM, HIDDEN_SIZE)
    assert mha.k_proj.weight.shape == (NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE)

    state = gqa.state_dict()
    for name in ("k_proj_moe_gen.weight", "v_proj_moe_gen.weight"):
        state[name] = repeat_kv_heads(state[name], HEAD_DIM, n_rep=NUM_HEADS // NUM_KV_HEADS)
    mha.load_state_dict(state)

    seen_kv_heads: list[int] = []

    def _recording_attention(*args: object, **kwargs: object) -> tuple[SequencePack, None]:
        seen_kv_heads.append(get_gen_seq(args[1]).shape[1])  # type: ignore[arg-type]
        return _reference_full_attention(*args, **kwargs)  # type: ignore[arg-type]

    gqa.dispatch_attention_fn = _reference_full_attention
    mha.dispatch_attention_fn = _recording_attention

    pack = _pack(num_und=5, num_gen=7)
    cos = torch.randn(12, HEAD_DIM)
    sin = torch.randn(12, HEAD_DIM)
    position_pack = (
        from_und_gen_splits(cos[:5], cos[5:], pack),
        from_und_gen_splits(sin[:5], sin[5:], pack),
    )
    gqa_out, _ = gqa(pack, attention_mask=object(), packed_position_embeddings=position_pack)
    mha_out, _ = mha(pack, attention_mask=object(), packed_position_embeddings=position_pack)

    assert seen_kv_heads == [NUM_HEADS]
    torch.testing.assert_close(get_und_seq(mha_out), get_und_seq(gqa_out))
    torch.testing.assert_close(get_gen_seq(mha_out), get_gen_seq(gqa_out))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("gen_heads", [None, NUM_HEADS])
@pytest.mark.parametrize("num_und", [0, 5])
def test_joint_training_preserves_seeded_lora_projection_order(
    dropout: float, gen_heads: int | None, num_und: int
) -> None:
    torch.manual_seed(21)
    attention = _attention(gen_heads).train()
    attention.dispatch_attention_fn = _reference_full_attention
    order = ("q_proj", "q_proj_moe_gen", "k_proj", "k_proj_moe_gen", "v_proj", "v_proj_moe_gen")
    inject_lora_pre_fsdp(
        attention, lora_rank=2, lora_alpha=4, lora_target_modules=",".join(order), lora_dropout=dropout
    )
    with torch.no_grad():
        for module in attention.modules():
            if isinstance(module, LoraInjectedLinear):
                module.lora_A.weight.normal_(std=0.2)
                module.lora_B.weight.normal_(std=0.2)
    pack = _pack(num_und, 7)
    cos, sin = torch.ones(num_und + 7, HEAD_DIM), torch.zeros(num_und + 7, HEAD_DIM)
    positions = (
        from_und_gen_splits(cos[:num_und], cos[num_und:], pack),
        from_und_gen_splits(sin[:num_und], sin[num_und:], pack),
    )
    # The pre-backport contract interleaves the two towers for each Q/K/V
    # projection. Fixing the seed alone cannot preserve dropout if this changes.
    torch.manual_seed(345)
    with torch.no_grad():
        expected = {
            name: getattr(attention, name)(get_gen_seq(pack) if name.endswith("_moe_gen") else get_und_seq(pack))
            for name in order
        }
    observed: dict[str, torch.Tensor] = {}

    def capture(name: str) -> Callable[[torch.nn.Module, tuple[object, ...], torch.Tensor], None]:
        def hook(module: torch.nn.Module, args: tuple[object, ...], output: torch.Tensor) -> None:
            observed[name] = output.detach().clone()

        return hook

    handles = [getattr(attention, name).register_forward_hook(capture(name)) for name in order]
    try:
        torch.manual_seed(345)
        with torch.no_grad():
            attention(pack, object(), positions, memory_value=SimpleNamespace(frame_idx=1, text_cache=None))
    finally:
        for handle in handles:
            handle.remove()
    assert tuple(observed) == order
    for name in order:
        torch.testing.assert_close(observed[name], expected[name], rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("training", [True, False])
def test_empty_caption_autograd_preserves_zero_projection_gradients(training: bool) -> None:
    attention = _attention(None).train(training)
    attention.dispatch_attention_fn = _reference_full_attention
    pack = _pack(0, 7)
    cos, sin = torch.ones(7, HEAD_DIM), torch.zeros(7, HEAD_DIM)
    positions = (from_und_gen_splits(cos[:0], cos, pack), from_und_gen_splits(sin[:0], sin, pack))
    output, _ = attention(pack, object(), positions, memory_value=SimpleNamespace(frame_idx=1, text_cache=None))
    get_gen_seq(output).square().sum().backward()
    for name in ("q_proj", "k_proj", "v_proj"):
        gradient = getattr(attention, name).weight.grad
        assert gradient is not None
        assert torch.count_nonzero(gradient) == 0


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("prefill", [True, False])
def test_text_prefill_and_generation_only_preserve_expanded_kv_heads(prefill: bool) -> None:
    attention = _attention(gen_num_key_value_heads=NUM_HEADS).eval()
    attention.dispatch_attention_fn = _reference_full_attention
    num_und, num_gen = (5, 0) if prefill else (0, 7)
    pack = _pack(num_und, num_gen)
    cos = torch.ones(num_und + num_gen, HEAD_DIM)
    sin = torch.zeros_like(cos)
    positions = (
        from_und_gen_splits(cos[:num_und], cos[num_und:], pack),
        from_und_gen_splits(sin[:num_und], sin[num_und:], pack),
    )
    with torch.no_grad():
        reference, _ = attention(pack, object(), positions)

    def reject_unused_projection(module: torch.nn.Module, args: tuple[object, ...]) -> None:
        raise AssertionError("the inactive pathway must not run its projection")

    suffix = "_moe_gen" if prefill else ""
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        getattr(attention, name + suffix).register_forward_pre_hook(reject_unused_projection)
    memory = SimpleNamespace(und_only=prefill, frame_idx=0 if prefill else 1, text_cache=None)
    with torch.no_grad():
        actual, cached = attention(pack, object(), positions, memory_value=memory)
    torch.testing.assert_close(get_und_seq(actual), get_und_seq(reference), rtol=0, atol=0)
    torch.testing.assert_close(get_gen_seq(actual), get_gen_seq(reference), rtol=0, atol=0)
    assert cached is not None
    assert cached[0].shape == (1, num_gen, NUM_HEADS, HEAD_DIM)
    assert cached[2].shape == (1, num_und, NUM_HEADS, HEAD_DIM)


@pytest.mark.L0
@pytest.mark.CPU
def test_gen_num_key_value_heads_must_be_a_multiple_of_und_kv_heads() -> None:
    with pytest.raises(ValueError, match="gen_num_key_value_heads"):
        _attention(gen_num_key_value_heads=3)


@pytest.mark.L0
@pytest.mark.CPU
def test_init_moe_repeats_und_kv_heads_into_wider_gen_projection() -> None:
    model = _language_model(gen_num_key_value_heads=NUM_HEADS)
    model.init_moe()
    attn = model.model.layers[0].self_attn
    n_rep = NUM_HEADS // NUM_KV_HEADS
    torch.testing.assert_close(attn.k_proj_moe_gen.weight, repeat_kv_heads(attn.k_proj.weight, HEAD_DIM, n_rep))
    torch.testing.assert_close(attn.v_proj_moe_gen.weight, repeat_kv_heads(attn.v_proj.weight, HEAD_DIM, n_rep))
    torch.testing.assert_close(attn.q_proj_moe_gen.weight, attn.q_proj.weight)


@pytest.mark.L0
@pytest.mark.CPU
def test_dcp_warm_start_expands_gqa_checkpoint_into_mha_model(tmp_path: Path) -> None:
    torch.manual_seed(0)
    gqa = _attention(gen_num_key_value_heads=None)
    mha = _attention(gen_num_key_value_heads=NUM_HEADS)
    gqa_state = {f"net.{k}": v for k, v in gqa.state_dict().items()}
    dcp.save(gqa_state, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True)

    state = {f"net.{k}": v.clone() for k, v in mha.state_dict().items()}
    reader = FileSystemReader(str(tmp_path))
    n_rep_by_fqn = _swap_in_checkpoint_kv_head_shapes(state, reader.read_metadata(), keys_to_skip_loading=[])
    assert n_rep_by_fqn == {"net.k_proj_moe_gen.weight": 2, "net.v_proj_moe_gen.weight": 2}
    dcp.load(state, storage_reader=reader, no_dist=True)
    _expand_loaded_kv_heads(state, n_rep_by_fqn, mha)

    for fqn, value in gqa_state.items():
        expected = repeat_kv_heads(value, HEAD_DIM, n_rep_by_fqn[fqn]) if fqn in n_rep_by_fqn else value
        torch.testing.assert_close(state[fqn], expected)


@pytest.mark.L0
@pytest.mark.CPU
def test_dcp_warm_start_keeps_initialized_values_of_skipped_kv_keys(tmp_path: Path) -> None:
    torch.manual_seed(0)
    gqa = _attention(gen_num_key_value_heads=None)
    mha = _attention(gen_num_key_value_heads=NUM_HEADS)
    gqa_state = {f"net.{k}": v for k, v in gqa.state_dict().items()}
    dcp.save(gqa_state, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True)

    keys_to_skip_loading = ["v_proj_moe_gen"]
    state = {f"net.{k}": v.clone() for k, v in mha.state_dict().items()}
    initialized_v = state["net.v_proj_moe_gen.weight"].clone()
    reader = FileSystemReader(str(tmp_path))
    n_rep_by_fqn = _swap_in_checkpoint_kv_head_shapes(state, reader.read_metadata(), keys_to_skip_loading)
    assert n_rep_by_fqn == {"net.k_proj_moe_gen.weight": 2}
    dcp.load(
        state,
        storage_reader=reader,
        planner=CustomLoadPlanner(keys_to_skip_loading=keys_to_skip_loading),
        no_dist=True,
    )
    _expand_loaded_kv_heads(state, n_rep_by_fqn, mha)

    torch.testing.assert_close(state["net.v_proj_moe_gen.weight"], initialized_v)
    torch.testing.assert_close(
        state["net.k_proj_moe_gen.weight"], repeat_kv_heads(gqa_state["net.k_proj_moe_gen.weight"], HEAD_DIM, 2)
    )

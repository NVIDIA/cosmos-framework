# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
Unit tests for the und_k_norm_for_gen QK-norm fix in PackedAttentionMoT.

Background
----------
Nemotron-3-2B has qk_norm_for_text=False (reasoner: Identity) but
qk_norm_for_diffusion=True (generator: RMSNorm).  In packed joint attention
this means the generator's full attention computes norm(Q_gen) · K_und_raw^T
where K_und_raw has uncontrolled magnitude, dominating the attention logits.

The fix (use_und_k_norm_for_gen=True) adds k_norm_und_for_gen (RMSNorm) that
normalises K_und specifically for the gen→und cross-attention path, while the
reasoner's own causal self-attention continues to use raw K_und.

Tests
-----
1. Init: k_norm_und_for_gen is None when disabled or for Qwen3 (both norms present).
2. Backward compat: passing packed_key_states_normalized=None is a no-op.
3. Gen scale invariance (two_way): gen output unchanged when K_und is scaled but
   normed keys are provided.
4. Reasoner uses raw K (two_way): reasoner output changes when K_und is scaled.
5. Gen scale invariance (three_way): same as (3) but for three_way attention.
"""

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.mot.attention import mot_attention
from cosmos_framework.model.mot.causal.memory_modules import ARTextLayerCache, MemoryValue
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_all_seq,
    from_und_gen_splits,
    get_gen_seq,
    get_num_real_tokens,
    get_und_seq,
)
from cosmos_framework.model.mot.unified_mot import (
    LayerTypes,
    MoTDecoderLayer,
    Nemotron3DenseVLMoTConfig,
    PackedAttentionMoT,
    Qwen3VLMoTConfig,
    _MoTConfigBase,
    _pad_packed_tokens_by_sample,
    _real_token_mask,
    _run_mlp,
)
from cosmos_framework.model.reasoner.nemotron.configuration_nemotron_3_dense_vl import (
    Nemotron3DenseVLTextConfig,
)
from cosmos_framework.model.reasoner.nemotron.nemotron_3_dense_vl import (
    Nemotron3DenseVLMLP,
    Nemotron3DenseVLRMSNorm,
)
from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import (
    Qwen3VLTextMLP,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    Qwen3VLMoeTextMLP,
    Qwen3VLMoeTextRMSNorm,
)
from cosmos_framework.runtime.manifests.mot import build_packed_sequence

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("normalized_text_keys", [False, True])
def test_ar_text_cache_reuses_layer_work_and_preserves_media_predictions(normalized_text_keys: bool) -> None:
    """Media changes each step; caption projections/MLP run once per chunk/branch."""
    config = Qwen3VLTextConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        num_hidden_layers=1,
    )
    layer = MoTDecoderLayer(
        config,
        layer_idx=0,
        layer_types=LayerTypes("qwen3_vl_dense"),
        qk_norm_for_text=False,
        qk_norm_for_diffusion=normalized_text_keys,
    ).eval()

    def dense_attention(
        q: SequencePack,
        k: SequencePack,
        v: SequencePack,
        mask: object,
        *,
        memory_value: MemoryValue,
        packed_key_states_normalized: SequencePack | None,
        **kwargs: object,
    ) -> tuple[SequencePack, None]:
        cache = memory_value.text_cache
        text_q, text_k, text_v = get_und_seq(q), get_und_seq(k), get_und_seq(v)  # each [S_text,H,D]
        if cache is not None and cache.attention_output is not None:
            text_out = cache.attention_output  # [S_text,H*D]
        else:
            text_out = (
                torch.nn.functional.scaled_dot_product_attention(
                    text_q.transpose(0, 1),
                    text_k.transpose(0, 1),
                    text_v.transpose(0, 1),
                    is_causal=True,
                )
                .transpose(0, 1)
                .flatten(-2)
            )  # [S_text,H*D]
            if cache is not None:
                cache.attention_output = text_out
        keys = k if packed_key_states_normalized is None else packed_key_states_normalized
        media_k = torch.cat((get_und_seq(keys), get_gen_seq(keys)))  # [S_text+S_gen,H,D]
        media_v = torch.cat((text_v, get_gen_seq(v)))  # [S_text+S_gen,H,D]
        media_out = (
            torch.nn.functional.scaled_dot_product_attention(
                get_gen_seq(q).transpose(0, 1),
                media_k.transpose(0, 1),
                media_v.transpose(0, 1),
            )
            .transpose(0, 1)
            .flatten(-2)
        )  # [S_gen,H*D]
        return from_und_gen_splits(text_out, media_out, q), None

    layer.self_attn.dispatch_attention_fn = dense_attention
    counts: dict[str, int] = {"q_proj": 0, "mlp": 0}

    def count(name: str) -> Callable[[torch.nn.Module, tuple[object, ...], object], None]:
        def hook(module: torch.nn.Module, args: tuple[object, ...], result: object) -> None:
            counts[name] += 1

        return hook

    layer.self_attn.q_proj.register_forward_hook(count("q_proj"))
    layer.mlp.register_forward_hook(count("mlp"))
    pack: SequencePack = {
        "causal_seq": torch.randn(3, 8),
        "full_only_seq": torch.randn(4, 8),  # [S_text,D], [S_gen,D]
        "is_sharded": False,
        "_num_causal_tokens": 3,
        "_num_full_tokens": 4,
        "sample_offsets": torch.tensor([0, 7], dtype=torch.int32),  # [B+1]
        "max_sample_len": 7,
        "max_causal_len": 3,
        "max_full_len": 4,
        "_causal_indices": torch.arange(3),  # [S_text]
        "_full_indices": torch.arange(3, 7),  # [S_gen]
        "_causal_seq_offsets": torch.tensor([0, 3], dtype=torch.int32),  # [B+1]
        "_full_only_seq_offsets": torch.tensor([0, 4], dtype=torch.int32),  # [B+1]
    }
    cos = from_und_gen_splits(torch.ones(3, 4), torch.ones(4, 4), pack)  # [S_text+S_gen,D_head]
    sin = from_und_gen_splits(torch.zeros(3, 4), torch.zeros(4, 4), pack)  # [S_text+S_gen,D_head]
    cache = ARTextLayerCache()
    memory = MemoryValue(text_cache=cache)
    with torch.no_grad():
        layer(pack, object(), (cos, sin), memory_value=memory)
        pack["full_only_seq"] = torch.randn(4, 8)  # [S_gen,D], next denoising timestep
        cached, _, cached_kv = layer(pack, object(), (cos, sin), memory_value=memory)
        assert counts == {"q_proj": 1, "mlp": 1}
        reference, _, reference_kv = layer(pack, object(), (cos, sin), memory_value=MemoryValue())
        torch.testing.assert_close(get_gen_seq(cached), get_gen_seq(reference), rtol=0, atol=0)
        torch.testing.assert_close(get_und_seq(cached), get_und_seq(reference), rtol=0, atol=0)
        assert cached_kv is not None and reference_kv is not None
        for actual, expected in zip(cached_kv, reference_kv, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Another chunk/CFG branch has a new cache, even at identical token shapes.
        pack["causal_seq"] = torch.randn(3, 8)  # [S_text,D]
        fresh, _, _ = layer(pack, object(), (cos, sin), memory_value=MemoryValue(text_cache=ARTextLayerCache()))
        uncached, _, _ = layer(pack, object(), (cos, sin), memory_value=MemoryValue())
        torch.testing.assert_close(get_gen_seq(fresh), get_gen_seq(uncached), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_decoder_target_only_path_skips_und_and_control_then_restores_full_layout() -> None:
    """Target-only Pass 2 runs modules on target rows and scatters them back."""
    hidden_size = 8
    head_dim = 4
    num_und = 3
    item_len = 4
    padded_gen_len = 10
    target_start = item_len
    target_end = target_start + item_len
    config = Qwen3VLTextConfig(
        hidden_size=hidden_size,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=head_dim,
        num_hidden_layers=1,
    )
    layer = MoTDecoderLayer(
        config,
        layer_idx=0,
        layer_types=LayerTypes("qwen3_vl_dense"),
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
    )

    class _RecordingTargetAttention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_shapes: tuple[torch.Size, torch.Size] | None = None

        def forward(
            self,
            pack: SequencePack,
            attention_mask: object,
            packed_position_embeddings: tuple[SequencePack, SequencePack],
            natten_metadata: dict | None = None,
            memory_value: object | None = None,
        ) -> tuple[SequencePack, None]:
            del attention_mask, natten_metadata, memory_value
            cos, _sin = packed_position_embeddings
            self.seen_shapes = (get_und_seq(pack).shape, get_gen_seq(pack).shape)
            assert get_und_seq(cos).shape[0] == 0
            assert get_gen_seq(cos).shape[0] == item_len
            target_attn = 2.0 * get_gen_seq(pack)  # [N_target,hidden_size]
            empty_und = target_attn.new_empty((0, hidden_size))  # [0,hidden_size]
            return from_und_gen_splits(empty_und, target_attn, pack), None

    recording_attention = _RecordingTargetAttention()
    layer.self_attn = recording_attention
    layer.input_layernorm = torch.nn.Identity()
    layer.input_layernorm_moe_gen = torch.nn.Identity()
    layer.post_attention_layernorm = torch.nn.Identity()
    layer.post_attention_layernorm_moe_gen = torch.nn.Identity()
    layer.mlp_moe_gen = torch.nn.Identity()

    und = torch.randn(num_und, hidden_size, requires_grad=True)  # [N_und,hidden_size]
    gen = torch.randn(padded_gen_len, hidden_size, requires_grad=True)  # [N_gen,hidden_size]
    pack: SequencePack = {
        "causal_seq": und,
        "full_only_seq": gen,
        "is_sharded": False,
        "sample_offsets": torch.tensor([0, num_und + 2 * item_len], dtype=torch.int32),  # [2]
        "max_sample_len": num_und + 2 * item_len,
        "max_causal_len": num_und,
        "max_full_len": 2 * item_len,
        "_causal_indices": torch.arange(num_und),  # [N_und]
        "_full_indices": torch.arange(num_und, num_und + 2 * item_len),  # [2*N_item]
        "_causal_seq_offsets": torch.tensor([0, num_und], dtype=torch.int32),  # [2]
        "_full_only_seq_offsets": torch.tensor([0, 2 * item_len], dtype=torch.int32),  # [2]
        "_causal_sample_ids": torch.zeros(num_und, dtype=torch.long),  # [N_und]
        "_full_only_sample_ids": torch.zeros(padded_gen_len, dtype=torch.long),  # [N_gen]
        "_num_causal_tokens": num_und,
        "_num_full_tokens": 2 * item_len,
    }
    cos = torch.ones(num_und, head_dim)  # [N_und,head_dim]
    gen_cos = torch.ones(padded_gen_len, head_dim)  # [N_gen,head_dim]
    position_pack = from_und_gen_splits(cos, gen_cos, pack)
    memory_value = SimpleNamespace(
        target_only_no_text=True,
        target_gen_start=target_start,
        target_gen_length=item_len,
    )

    output, metadata, kv_to_store = layer(
        pack,
        attention_mask=object(),
        packed_position_embeddings=(position_pack, position_pack),
        memory_value=memory_value,
        gen_only=True,
    )
    assert metadata == {}
    assert kv_to_store is None
    assert recording_attention.seen_shapes == (torch.Size([0, hidden_size]), torch.Size([item_len, hidden_size]))
    output_gen = get_gen_seq(output)  # [N_gen,hidden_size]
    torch.testing.assert_close(output_gen[:target_start], torch.zeros_like(output_gen[:target_start]))
    torch.testing.assert_close(output_gen[target_start:target_end], 6.0 * gen[target_start:target_end])
    torch.testing.assert_close(output_gen[target_end:], torch.zeros_like(output_gen[target_end:]))
    torch.testing.assert_close(get_und_seq(output), torch.zeros_like(und))

    output_gen.sum().backward()
    expected_gen_grad = torch.zeros_like(gen)  # [N_gen,hidden_size]
    expected_gen_grad[target_start:target_end] = 6.0
    torch.testing.assert_close(gen.grad, expected_gen_grad)
    assert und.grad is None


@pytest.mark.L0
@pytest.mark.CPU
def test_pad_packed_tokens_by_sample_supports_unequal_prompt_lengths() -> None:
    """Sample-major packed prompts become independent padded cache rows."""
    tokens = torch.arange(8 * 2 * 3, dtype=torch.float32).reshape(8, 2, 3)  # [S_padded,H,D]

    padded = _pad_packed_tokens_by_sample(tokens, (2, 4), num_real_tokens=6)  # [B,S_max,H,D]

    assert padded.shape == (2, 4, 2, 3)
    torch.testing.assert_close(padded[0, :2], tokens[:2])
    assert torch.count_nonzero(padded[0, 2:]) == 0
    torch.testing.assert_close(padded[1], tokens[2:6])


@pytest.mark.L0
@pytest.mark.CPU
def test_pad_packed_tokens_by_sample_preserves_single_sample_layout() -> None:
    """B=1 produces the same leading-token tensor as the legacy unsqueeze path."""
    tokens = torch.arange(7 * 2 * 3, dtype=torch.float32).reshape(7, 2, 3)  # [S_padded,H,D]

    padded = _pad_packed_tokens_by_sample(tokens, (5,), num_real_tokens=5)  # [1,S_real,H,D]
    legacy = tokens[:5].unsqueeze(0)  # [1,S_real,H,D]

    torch.testing.assert_close(padded, legacy)
    assert padded.data_ptr() == tokens.data_ptr()  # a view, like the legacy unsqueeze


@pytest.mark.L0
@pytest.mark.CPU
def test_pad_packed_tokens_by_sample_single_sample_is_the_legacy_unsqueeze() -> None:
    """B=1 must not reshape by length: under dynamic shapes the length is symbolic and the traced
    und stream of a gen-only frame is empty, where ``view(1, n, ...)`` fails while ``unsqueeze`` is exact."""
    import torch._dynamo

    empty = torch.empty(0, 2, 3)  # [0,H,D] und stream of a gen-only frame
    out = _pad_packed_tokens_by_sample(empty, (0,), num_real_tokens=0)
    assert out.shape == (1, 0, 2, 3)

    def split(tokens: torch.Tensor, und_len: torch.Tensor) -> torch.Tensor:
        n = int(und_len.shape[0])  # symbolic under dynamic=True, like pack["_num_causal_tokens"]
        return _pad_packed_tokens_by_sample(tokens[:n], (n,), n)

    compiled = torch.compile(split, backend="eager", dynamic=True, fullgraph=True)
    tokens = torch.arange(5 * 2 * 3, dtype=torch.float32).reshape(5, 2, 3)
    for n in (5, 3, 0):
        torch.testing.assert_close(compiled(tokens, torch.zeros(n)), tokens[:n].unsqueeze(0))
    torch._dynamo.reset()


@pytest.mark.L0
@pytest.mark.CPU
def test_pad_packed_tokens_by_sample_traces_with_symbolic_lengths() -> None:
    """Per-block CUDA graphs compile the block with dynamic shapes: the row split must trace with SymInt lengths."""
    import torch._dynamo

    def split_rows(tokens: torch.Tensor, rows: int) -> torch.Tensor:
        gen_len = tokens.shape[0] - 3  # symbolic under dynamic=True (3 padding rows)
        return _pad_packed_tokens_by_sample(tokens, (gen_len // rows,) * rows, gen_len)

    compiled = torch.compile(split_rows, backend="eager", dynamic=True, fullgraph=True)
    for n_real, rows in ((6, 1), (8, 2), (12, 3)):
        tokens = torch.arange((n_real + 3) * 2 * 3, dtype=torch.float32).reshape(n_real + 3, 2, 3)  # [S_padded,H,D]
        torch.testing.assert_close(compiled(tokens, rows), tokens[:n_real].view(rows, n_real // rows, 2, 3))
    torch._dynamo.reset()


@pytest.mark.L0
@pytest.mark.CPU
def test_pad_packed_tokens_by_sample_equal_lengths_are_a_view() -> None:
    """Equal per-sample lengths (every AR generation split) need no copy."""
    tokens = torch.arange(9 * 2 * 3, dtype=torch.float32).reshape(9, 2, 3)  # [S_padded,H,D]
    batched = _pad_packed_tokens_by_sample(tokens, (3, 3), num_real_tokens=6)  # [2,3,H,D]
    assert batched.shape == (2, 3, 2, 3)
    assert batched.data_ptr() == tokens.data_ptr()
    torch.testing.assert_close(batched[1], tokens[3:6])
    with pytest.raises(AssertionError):
        _pad_packed_tokens_by_sample(tokens, (3, 2), num_real_tokens=6)


NUM_Q_HEADS = 8
NUM_KV_HEADS = 2
HEAD_DIM = 64


def _make_tiny_nemotron_config() -> Nemotron3DenseVLTextConfig:
    return Nemotron3DenseVLTextConfig(
        hidden_size=NUM_Q_HEADS * HEAD_DIM,
        num_attention_heads=NUM_Q_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        num_hidden_layers=1,
        attention_bias=False,
    )


def _make_tiny_qwen3_config() -> Qwen3VLTextConfig:
    return Qwen3VLTextConfig(
        hidden_size=NUM_Q_HEADS * HEAD_DIM,
        num_attention_heads=NUM_Q_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        num_hidden_layers=1,
        attention_bias=False,
    )


# ---------------------------------------------------------------------------
# 1. Init tests (CPU, L0)
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_k_norm_und_for_gen_disabled_by_default():
    """k_norm_und_for_gen must be None when use_und_k_norm_for_gen=False (default)."""
    config = _make_tiny_nemotron_config()
    layer_types = LayerTypes("nemotron_dense")
    attn = PackedAttentionMoT(
        config,
        layer_idx=0,
        layer_types=layer_types,
        qk_norm_for_text=False,
        qk_norm_for_diffusion=True,
        use_und_k_norm_for_gen=False,
    )
    assert attn.k_norm_und_for_gen is None


@pytest.mark.L0
@pytest.mark.CPU
def test_k_norm_und_for_gen_not_created_when_both_pathways_have_norm():
    """k_norm_und_for_gen must be None when qk_norm_for_text=True (Qwen3 config).

    When the reasoner already has QK norm, K_und is already normalised — no fix needed.
    """
    config = _make_tiny_qwen3_config()
    layer_types = LayerTypes("qwen3_vl_dense")
    attn = PackedAttentionMoT(
        config,
        layer_idx=0,
        layer_types=layer_types,
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
        use_und_k_norm_for_gen=True,  # flag on, but condition not met
    )
    assert attn.k_norm_und_for_gen is None


@pytest.mark.L0
@pytest.mark.CPU
def test_k_norm_und_for_gen_created_for_nemotron_when_enabled():
    """k_norm_und_for_gen must be an RMSNorm with weight=1 for Nemotron + flag enabled."""
    config = _make_tiny_nemotron_config()
    layer_types = LayerTypes("nemotron_dense")
    attn = PackedAttentionMoT(
        config,
        layer_idx=0,
        layer_types=layer_types,
        qk_norm_for_text=False,
        qk_norm_for_diffusion=True,
        use_und_k_norm_for_gen=True,
    )
    assert attn.k_norm_und_for_gen is not None
    assert isinstance(attn.k_norm_und_for_gen, Nemotron3DenseVLRMSNorm)
    assert attn.k_norm_und_for_gen.weight.shape == (attn.head_dim,)
    # weight initialised to 1 → pure RMSNorm at step 0
    torch.testing.assert_close(attn.k_norm_und_for_gen.weight, torch.ones(attn.head_dim))


def _make_guard_attention() -> PackedAttentionMoT:
    return PackedAttentionMoT(
        _make_tiny_qwen3_config(),
        layer_idx=0,
        layer_types=LayerTypes("qwen3_vl_dense"),
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_replicated_projection_guard_preserves_every_optional_memory_default() -> None:
    attention = _make_guard_attention()
    missing_every_optional_attribute = object()

    assert not attention._uses_replicated_attention_io_local_head_o_proj(missing_every_optional_attribute)
    attention.replicated_attention_io_local_head_o_proj = True
    assert not attention._uses_replicated_attention_io_local_head_o_proj(None)
    assert not attention._uses_replicated_attention_io_local_head_o_proj(missing_every_optional_attribute)
    assert attention._uses_replicated_attention_io_local_head_o_proj(SimpleNamespace(frame_idx=1))
    assert attention._uses_replicated_attention_io_local_head_o_proj(
        SimpleNamespace(post_saturation_static_compile=True)
    )
    assert not attention._uses_replicated_attention_io_local_head_o_proj(
        SimpleNamespace(post_saturation_static_compile=False, frame_idx=0, for_cuda_graphs=True)
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_replicated_projection_guard_excludes_cuda_graphs_after_either_enable_signal() -> None:
    attention = _make_guard_attention()
    attention.replicated_attention_io_local_head_o_proj = True

    assert not attention._uses_replicated_attention_io_local_head_o_proj(
        SimpleNamespace(post_saturation_static_compile=True, frame_idx=0, for_cuda_graphs=True)
    )
    assert not attention._uses_replicated_attention_io_local_head_o_proj(
        SimpleNamespace(post_saturation_static_compile=False, frame_idx=1, for_cuda_graphs=True)
    )


# -----------------------------------------------------------------------------
# MLP padding mask
# -----------------------------------------------------------------------------


def test_real_token_mask_marks_the_trailing_padding() -> None:
    mask = _real_token_mask(num_rows=5, num_real_tokens=3, device=torch.device("cpu"))  # [5]

    assert mask.dtype is torch.bool
    torch.testing.assert_close(mask, torch.tensor([True, True, True, False, False]))


def test_real_token_mask_of_an_unpadded_stream_is_all_real() -> None:
    mask = _real_token_mask(num_rows=4, num_real_tokens=4, device=torch.device("cpu"))  # [4]

    assert bool(mask.all())


def test_real_token_mask_keeps_the_shape_independent_of_the_token_count() -> None:
    """The point of the mask: the stream's length is what it is, however many rows are real.

    The slicing this replaced made the MLP input's length a function of the count, which is
    what torch.compile then guarded on and recompiled over.
    """
    lengths = {_real_token_mask(8, count, torch.device("cpu")).shape[0] for count in (0, 1, 7, 8)}

    assert lengths == {8}


def test_run_mlp_zeroes_padding_rows_before_a_dense_mlp_sees_them() -> None:
    """A non-finite value left in the padding must not reach the MLP's weight gradients."""
    mlp = torch.nn.Linear(2, 2, bias=False)
    hidden_states = torch.tensor([[1.0, 2.0], [torch.inf, torch.nan]])  # [2,2]
    token_mask = _real_token_mask(num_rows=2, num_real_tokens=1, device=hidden_states.device)  # [2]

    output, lbl_metadata = _run_mlp(mlp, hidden_states, token_mask)
    output.sum().backward()

    assert lbl_metadata is None
    assert bool(torch.isfinite(output).all())
    assert bool(torch.isfinite(mlp.weight.grad).all())


# -----------------------------------------------------------------------------
# LayerTypes
# -----------------------------------------------------------------------------


def test_layer_types_qwen3_vl_dense() -> None:
    lt = LayerTypes("qwen3_vl_dense")
    assert lt.mlp is Qwen3VLTextMLP
    assert lt.rms_norm is Qwen3VLTextRMSNorm
    assert lt.is_moe is False


def test_layer_types_qwen3_vl_moe() -> None:
    lt = LayerTypes("qwen3_vl_moe")
    assert lt.mlp is Qwen3VLMoeTextMLP
    assert lt.rms_norm is Qwen3VLMoeTextRMSNorm
    assert lt.is_moe is True


def test_layer_types_nemotron_dense() -> None:
    lt = LayerTypes("nemotron_dense")
    assert lt.mlp is Nemotron3DenseVLMLP
    assert lt.rms_norm is Nemotron3DenseVLRMSNorm
    assert lt.is_moe is False


def test_layer_types_unknown_variant_raises() -> None:
    with pytest.raises(ValueError, match="Unknown LayerTypes variant"):
        LayerTypes("not_a_real_variant")


# -----------------------------------------------------------------------------
# _MoTConfigBase and subclasses
# -----------------------------------------------------------------------------


def test_mot_config_base_full_config_sentinel_raises() -> None:
    # The base class leaves _full_config_cls as type(None); accessing
    # full_config must raise ValueError before any HF instantiation.
    cfg = _MoTConfigBase({})
    with pytest.raises(ValueError, match="No _full_config_cls"):
        _ = cfg.full_config


def test_mot_config_base_text_config_sentinel_raises() -> None:
    cfg = _MoTConfigBase({})
    with pytest.raises(ValueError, match="No _text_config_cls"):
        _ = cfg.text_config


def test_mot_config_base_vision_config_sentinel_raises() -> None:
    # include_visual=True with a vision_config sub-section reaches the
    # _vision_config_cls sentinel check (still type(None) on the base).
    cfg = _MoTConfigBase({"vision_config": {"foo": 1}}, include_visual=True)
    with pytest.raises(ValueError, match="No _vision_config_cls"):
        _ = cfg.vision_config


def test_text_config_flat_vs_nested_agree() -> None:
    flat = Qwen3VLMoTConfig({"num_hidden_layers": 7})
    nested = Qwen3VLMoTConfig({"text_config": {"num_hidden_layers": 7}})
    assert flat.text_config.num_hidden_layers == 7
    assert nested.text_config.num_hidden_layers == 7


def test_text_config_overrides_win() -> None:
    # text_config_overrides must beat the JSON defaults (SMOKE-style shrink).
    cfg = Qwen3VLMoTConfig(
        {"num_hidden_layers": 99},
        text_config_overrides={"num_hidden_layers": 2},
    )
    assert cfg.text_config.num_hidden_layers == 2


def test_nemotron_transform_text_dict_folds_56_to_28() -> None:
    cfg = Nemotron3DenseVLMoTConfig({})
    folded = cfg._transform_text_dict({"num_hidden_layers": 56})
    assert folded["num_hidden_layers"] == 28


def test_nemotron_transform_text_dict_identity_otherwise() -> None:
    cfg = Nemotron3DenseVLMoTConfig({})
    untouched = cfg._transform_text_dict({"num_hidden_layers": 12})
    assert untouched["num_hidden_layers"] == 12


def test_vision_config_none_when_not_included() -> None:
    cfg = Qwen3VLMoTConfig({"text_config": {"num_hidden_layers": 2}})
    assert cfg.vision_config is None


def test_vision_config_missing_subsection_raises() -> None:
    cfg = Qwen3VLMoTConfig({"text_config": {"num_hidden_layers": 2}}, include_visual=True)
    with pytest.raises(ValueError, match="requires a vision_config sub-section"):
        _ = cfg.vision_config


def test_from_json_file_round_trips(tmp_path) -> None:
    payload = {"text_config": {"num_hidden_layers": 5}, "image_token_id": 42}
    json_path = tmp_path / "cfg.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    cfg = Qwen3VLMoTConfig.from_json_file(str(json_path))
    assert isinstance(cfg, Qwen3VLMoTConfig)
    assert cfg.config_dict == payload
    assert cfg.text_config.num_hidden_layers == 5


@pytest.mark.L0
@pytest.mark.CPU
def test_edge_policy_legacy_nemotron_config_path(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    legacy = Path("cosmos_framework/model/reasoner/nemotron_3_dense_vl/configs/Nemotron-2B-Dense-VL.json")
    current = Path(__file__).resolve().parents[1] / "reasoner/nemotron/configs" / legacy.name
    config = Nemotron3DenseVLMoTConfig.from_json_file(str(legacy))
    assert config.config_dict == json.loads(current.read_text(encoding="utf-8"))

    legacy.parent.mkdir(parents=True)
    legacy.write_text('{"hidden_size": 64}', encoding="utf-8")
    assert Nemotron3DenseVLMoTConfig.from_json_file(str(legacy)).config_dict == {"hidden_size": 64}
    with pytest.raises(FileNotFoundError):
        Nemotron3DenseVLMoTConfig.from_json_file(str(legacy.with_name("unknown.json")))


# ---------------------------------------------------------------------------
# Generation tower over externally supplied text K/V
# ---------------------------------------------------------------------------


def _reference_packed_attention(
    query: torch.Tensor,  # [1,N_q,H,D]
    key: torch.Tensor,  # [1,N_kv,H_kv,D]
    value: torch.Tensor,  # [1,N_kv,H_kv,D]
    is_causal: bool = False,
    causal_type: object | None = None,
    cumulative_seqlen_Q: torch.Tensor | None = None,  # [S+1]
    cumulative_seqlen_KV: torch.Tensor | None = None,  # [S+1]
    max_seqlen_Q: int | None = None,
    max_seqlen_KV: int | None = None,
) -> torch.Tensor:  # [1,N_q,H,D]
    """CPU stand-in for the varlen ``attention`` frontend: per-segment SDPA, rows outside every segment zero."""
    del causal_type, max_seqlen_Q, max_seqlen_KV  # every causal segment here is square, so top-left is exact
    q, k, v = query[0], key[0], value[0]
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)  # [N_kv,H,D]
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)  # [N_kv,H,D]
    q_offsets = [0, q.shape[0]] if cumulative_seqlen_Q is None else cumulative_seqlen_Q.tolist()
    kv_offsets = [0, k.shape[0]] if cumulative_seqlen_KV is None else cumulative_seqlen_KV.tolist()
    output = torch.zeros_like(q)  # [N_q,H,D]
    for q_start, q_end, kv_start, kv_end in zip(q_offsets[:-1], q_offsets[1:], kv_offsets[:-1], kv_offsets[1:]):
        if q_end > q_start:
            output[q_start:q_end] = torch.nn.functional.scaled_dot_product_attention(
                q[q_start:q_end].transpose(0, 1),
                k[kv_start:kv_end].transpose(0, 1),
                v[kv_start:kv_end].transpose(0, 1),
                is_causal=is_causal,
            ).transpose(0, 1)
    return output.unsqueeze(0)


def _tiny_generator_test_config() -> Qwen3VLTextConfig:
    return Qwen3VLTextConfig(
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=1,
    )


def _assert_generator_half_reproduces_the_layer(
    device: torch.device, dtype: torch.dtype, gen_num_key_value_heads: int | None, **tolerances: float
) -> None:
    """Recompute a MoT layer's generation rows from its own text K/V through the generator-only entry points.

    A separate reasoner hands ``forward_generator_with_text_kv`` its normalized, rotated text keys and
    values; fed this layer's own und K/V instead, the generation rows must equal the joint ``forward``.
    """
    torch.manual_seed(3)
    config = _tiny_generator_test_config()
    layer = (
        MoTDecoderLayer(
            config,
            layer_idx=0,
            layer_types=LayerTypes("qwen3_vl_dense"),
            qk_norm_for_text=True,
            qk_norm_for_diffusion=True,
            gen_num_key_value_heads=gen_num_key_value_heads,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    with torch.no_grad():
        for parameter in layer.parameters():  # non-trivial norm weights and projections
            if parameter.ndim == 1:
                parameter.normal_(1.0, 0.1)
            else:
                parameter.normal_(0.0, 0.2)

    # Two samples, each [text | media]; non-contiguous positions so a wrong RoPE table would show.
    pack, attention_mask, _ = build_packed_sequence(
        "two_way",
        packed_sequence=torch.randn(10, config.hidden_size, device=device, dtype=dtype),
        attn_modes=["causal", "full", "causal", "full"],
        split_lens=[4, 2, 2, 2],
        sample_lens=[6, 4],
        packed_und_token_indexes=torch.tensor([0, 1, 2, 3, 6, 7], device=device),
        packed_gen_token_indexes=torch.tensor([4, 5, 8, 9], device=device),
        num_heads=config.num_attention_heads,
        head_dim=config.head_dim,
        num_layers=1,
        is_image_batch=True,
    )
    positions = torch.tensor([3, 4, 5, 6, 7, 8, 11, 12, 13, 14], device=device)
    rotary = Qwen3VLTextRotaryEmbedding(config).to(device)
    cos, sin = rotary(get_gen_seq(pack), positions[None])  # [1,N,hd] each
    position_embeddings = (from_all_seq(cos[0], pack), from_all_seq(sin[0], pack))
    kv_heads, head_dim = config.num_key_value_heads, config.head_dim

    with torch.no_grad():
        native, _, _ = layer(pack, attention_mask, position_embeddings)

        attention = layer.self_attn
        normed_text = layer.input_layernorm(get_und_seq(pack))  # [N_und,D]
        text_key = attention.k_norm(attention.k_proj(normed_text).view(-1, kv_heads, head_dim))  # [N_und,H_kv,hd]
        text_value = attention.v_proj(normed_text).view(-1, kv_heads, head_dim)  # [N_und,H_kv,hd]
        _, text_key = attention._apply_rotary_pos_emb(
            text_key,
            text_key,
            get_und_seq(position_embeddings[0]),
            get_und_seq(position_embeddings[1]),
            unsqueeze_dim=1,
        )  # [N_und,H_kv,hd]
        generator_attention = attention.forward_generator_with_text_kv(
            layer._normalize_generator_input(pack), text_key, text_value, pack, position_embeddings
        )  # [N_gen,D]
        _, gen_len = get_num_real_tokens(pack)
        generator, _ = layer._forward_generator_mlp(get_gen_seq(pack) + generator_attention, pack, gen_len)

    torch.testing.assert_close(generator, get_gen_seq(native), **tolerances)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("gen_num_key_value_heads", [None, 4], ids=["shared-gqa", "gen-mha"])
def test_generator_with_text_kv_reproduces_the_joint_layer(
    gen_num_key_value_heads: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real two-way plumbing (``two_way_attention`` and its generator half) over a CPU kernel.
    monkeypatch.setattr(mot_attention, "attention", _reference_packed_attention)
    _assert_generator_half_reproduces_the_layer(torch.device("cpu"), torch.float32, gen_num_key_value_heads)


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the varlen attention kernels")
@pytest.mark.parametrize("gen_num_key_value_heads", [None, 4], ids=["shared-gqa", "gen-mha"])
def test_generator_with_text_kv_reproduces_the_joint_layer_on_varlen_kernels(
    gen_num_key_value_heads: int | None,
) -> None:
    _assert_generator_half_reproduces_the_layer(
        torch.device("cuda"), torch.bfloat16, gen_num_key_value_heads, rtol=2e-2, atol=2e-2
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "case", ["unpadded-key-and-value", "unpadded-value", "extra-rows", "wrong-kv-heads", "wrong-head-dim"]
)
def test_generator_with_text_kv_rejects_text_kv_that_does_not_match_the_padded_pack(case: str) -> None:
    """Text K/V must have one row per und row of the pack, padding included.

    Six real text tokens pad to seven here. Handing over the six real rows used to build an 11-row
    ``[text ; generation]`` buffer under offsets ending at 12, which a varlen kernel reads out of bounds.
    """
    torch.manual_seed(5)
    config = _tiny_generator_test_config()
    attention = PackedAttentionMoT(
        config,
        layer_idx=0,
        layer_types=LayerTypes("qwen3_vl_dense"),
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
        include_und_pathway=False,
    ).eval()
    pack, _, _ = build_packed_sequence(
        "two_way",
        packed_sequence=torch.randn(10, config.hidden_size),
        attn_modes=["causal", "full", "causal", "full"],
        split_lens=[4, 2, 2, 2],
        sample_lens=[6, 4],
        packed_und_token_indexes=torch.tensor([0, 1, 2, 3, 6, 7]),
        packed_gen_token_indexes=torch.tensor([4, 5, 8, 9]),
        num_heads=config.num_attention_heads,
        head_dim=config.head_dim,
        num_layers=1,
        is_image_batch=True,
    )
    num_real_text, _ = get_num_real_tokens(pack)
    num_text_rows = get_und_seq(pack).shape[0]
    assert (num_real_text, num_text_rows) == (6, 7)  # the pad segment adds one und row
    rotary = Qwen3VLTextRotaryEmbedding(config)
    cos, sin = rotary(get_gen_seq(pack), torch.arange(10)[None])  # [1,N,hd] each
    position_embeddings = (from_all_seq(cos[0], pack), from_all_seq(sin[0], pack))

    kv_heads, head_dim = config.num_key_value_heads, config.head_dim
    text_key = torch.randn(num_text_rows, kv_heads, head_dim)  # [N_und,H_kv,hd]
    text_value = torch.randn(num_text_rows, kv_heads, head_dim)  # [N_und,H_kv,hd]
    if case == "unpadded-key-and-value":
        text_key, text_value = text_key[:num_real_text], text_value[:num_real_text]
    elif case == "unpadded-value":
        text_value = text_value[:num_real_text]
    elif case == "extra-rows":
        text_key = torch.cat((text_key, text_key[:1]))
        text_value = torch.cat((text_value, text_value[:1]))
    elif case == "wrong-kv-heads":
        text_key = text_key.repeat_interleave(2, dim=1)
        text_value = text_value.repeat_interleave(2, dim=1)
    else:
        text_key, text_value = text_key[..., : head_dim // 2], text_value[..., : head_dim // 2]

    with torch.no_grad(), pytest.raises(ValueError, match="External text K/V must cover every und row"):
        attention.forward_generator_with_text_kv(
            get_gen_seq(pack).new_zeros(get_gen_seq(pack).shape), text_key, text_value, pack, position_embeddings
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_generator_only_layer_builds_the_same_generation_tower() -> None:
    """``include_und_pathway=False`` drops exactly the und tower; the generation tower's state is unchanged."""
    config = _tiny_generator_test_config()
    layer_types = LayerTypes("qwen3_vl_dense")
    joint = MoTDecoderLayer(
        config, layer_idx=0, layer_types=layer_types, qk_norm_for_text=True, qk_norm_for_diffusion=True
    )
    generator_only = MoTDecoderLayer(
        config,
        layer_idx=0,
        layer_types=layer_types,
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
        include_und_pathway=False,
    )
    joint_shapes = {name: tensor.shape for name, tensor in joint.state_dict().items()}
    generator_shapes = {name: tensor.shape for name, tensor in generator_only.state_dict().items()}
    assert generator_shapes == {name: shape for name, shape in joint_shapes.items() if "_moe_gen" in name}

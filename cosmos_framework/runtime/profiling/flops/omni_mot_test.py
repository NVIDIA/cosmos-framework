# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from decimal import Decimal
from types import SimpleNamespace

import pytest

from cosmos_framework.runtime.profiling.flops.omni_mot import (
    OmniMoTModelDescriptor,
    _compute_per_sample_attn_flops,
    _extract_padding_tokens,
    compute_omni_mot_flops_per_batch,
    get_omni_mot_model_descriptor,
)
from cosmos_framework.runtime.profiling.flops.primitives import compute_linear_flops
from cosmos_framework.runtime.profiling.flops.qwen3_vl import (
    compute_attention_flops,
    compute_layernorm_flops,
    compute_mlp_flops,
    compute_qwen3vl_flops,
    compute_qwen3vl_flops_from_config,
    compute_text_decoder_flops,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# ---------------------------------------------------------------------------
# Shared tiny config: D=8, 1 layer, 2 Q-heads, 2 KV-heads, head_dim=4
# ---------------------------------------------------------------------------


def _mini_cfg(**overrides: object) -> object:
    defaults: dict[str, object] = dict(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=16,
        vocab_size=32,
        use_moe=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        decoder_sparse_step=1,
        latent_patch_size=2,
        latent_channel_size=4,
        action_dim=8,
        sound_dim=8,
        frequency_embedding_size=8,
        predict_text_tokens=False,
    )
    defaults.update(overrides)
    return get_omni_mot_model_descriptor(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _extract_padding_tokens
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_extract_padding_tokens_complete_pairs_returns_zero() -> None:
    # [causal, full, causal, full] — every causal is paired with a full
    assert _extract_padding_tokens([4, 4, 3, 2], ["causal", "full", "causal", "full"]) == 0


@pytest.mark.L0
def test_extract_padding_tokens_trailing_causal_is_padding() -> None:
    # [causal, full, causal] — the trailing lone causal is padding
    assert _extract_padding_tokens([4, 4, 5], ["causal", "full", "causal"]) == 5


@pytest.mark.L0
def test_extract_padding_tokens_lone_causal_only() -> None:
    # A single lone causal entry — the whole thing is padding
    assert _extract_padding_tokens([7], ["causal"]) == 7


# ---------------------------------------------------------------------------
# _compute_per_sample_attn_flops
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_per_sample_attn_flops() -> None:
    # Batch mode: S_gen=0 → gen_attn must be zero; und uses the causal S^2 formula
    und_attn, gen_attn = _compute_per_sample_attn_flops(n_heads=2, d_head=4, B=1, S_und=4, S_gen=0)
    assert und_attn == Decimal(4 * 1 * 2 * 4 * 4 * 4)
    assert gen_attn == Decimal(0)

    # Packed mode: two samples (und=4, gen=4) and (und=3, gen=2)
    n, d = 2, 4
    und_attn, gen_attn = _compute_per_sample_attn_flops(
        n_heads=n,
        d_head=d,
        B=1,
        S_und=7,  # total across samples (not used in packed mode)
        S_gen=6,
        split_lens=[4, 4, 3, 2],
        attn_modes=["causal", "full", "causal", "full"],
    )
    assert und_attn == Decimal(4 * n * d * (4 * 4 + 3 * 3))
    assert gen_attn == Decimal(4 * n * d * (4 * (4 + 4) + 2 * (3 + 2)))


@pytest.mark.L0
def test_a_lone_full_generation_split_attends_over_itself_and_is_not_zero_attention() -> None:
    # ``skip_text_tokens`` (the text-free unconditional CFG branch) packs one generation split with no text split.
    n, d = 2, 4
    und_attn, gen_attn = _compute_per_sample_attn_flops(
        n_heads=n, d_head=d, B=1, S_und=0, S_gen=5, split_lens=[5], attn_modes=["full"]
    )
    assert und_attn == Decimal(0)
    assert gen_attn == Decimal(4 * n * d * 5 * 5)
    # Mixed with a normal (text, generation) pair: both are counted.
    und_attn, gen_attn = _compute_per_sample_attn_flops(
        n_heads=n, d_head=d, B=1, S_und=3, S_gen=7, split_lens=[3, 2, 5], attn_modes=["causal", "full", "full"]
    )
    assert und_attn == Decimal(4 * n * d * 3 * 3)
    assert gen_attn == Decimal(4 * n * d * (2 * (3 + 2) + 5 * 5))


@pytest.mark.L0
def test_text_free_generation_pack_counts_generator_attention_end_to_end() -> None:
    breakdown: dict[str, Decimal] = {}
    compute_omni_mot_flops_per_batch(
        cfg=_mini_cfg(),
        B=1,
        text_tokens=0,
        vision_tokens=6,
        vision_gen=True,
        backwardpass_ratio=0.0,
        split_lens=[6],
        attn_modes=["full"],
        include_padding=False,
        use_activation_checkpointing=False,
        breakdown=breakdown,
    )
    assert breakdown["generator_attention"] > 0


# ---------------------------------------------------------------------------
# compute_omni_mot_flops_per_batch
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_forward_only_golden_value_no_gen_tokens() -> None:
    """Verify the exact forward FLOPs for a minimal dense config with no gen tokens.

    Manual derivation (D=8, n_heads=2, n_kv_heads=2, d_head=4, intermediate=16,
    B=1, S_und=4, S_gen=0, 1 layer):

      q_dim = kv_dim = 8

      attn_und_proj  = 3 × 2×1×4×8×8               = 1 536   (Q, K, V projections)
      und_attn_dot   = 4×1×2×4×4×4                  =   512
      attn_o_proj    = 2×1×4×8×8                    =   512
      attn_qk_norm   = 2 × (5×1×4×2×4)             =   320   (Q-norm + KV-norm, und only)
      und_softmax    = 512 × (5/16)                 =   160
      layer_attn     = 1536 + 320 + 512 + 512 + 160 = 3 040

      Wait — layer_attn = attn_und_proj + attn_gen_proj + attn_qk_norm + attn_dot + attn_o_proj
                        = 1536 + 0 + 320 + 512 + 512  = 2 880
      layer_softmax  = 160
      dense_mlp(4)   = compute_mlp_flops(4,8,16)    = 3 264  (gate+up+down=3072, act+mul=192)
      layer_norm     = 2 × (5×1×4×8)               =   320
      layer_flops    = 2880 + 3264 + 320 + 160      = 6 624

      final_norm     = 5×1×4×8                      =   160
      fp             = 6624 + 160                   = 6 784
    """
    cfg = _mini_cfg()
    total = compute_omni_mot_flops_per_batch(cfg, B=1, text_tokens=4, vision_tokens=0, backwardpass_ratio=0.0)
    assert total == Decimal(6784)


@pytest.mark.L0
def test_total_equals_forward_times_one_plus_backward_ratio() -> None:
    """total = fp × (1 + ratio) when freeze_und=False and AC=False."""
    cfg = _mini_cfg()
    fp = compute_omni_mot_flops_per_batch(cfg, B=1, text_tokens=4, vision_tokens=0, backwardpass_ratio=0.0)
    total = compute_omni_mot_flops_per_batch(cfg, B=1, text_tokens=4, vision_tokens=0, backwardpass_ratio=2.0)
    assert total == 3 * fp


@pytest.mark.L0
@pytest.mark.parametrize("context_parallel_size", [2, 4])
def test_context_parallel_scales_transformer_flops_per_device(context_parallel_size: int) -> None:
    """With no outside projections, all estimated FLOPs are sharded by CP."""
    cfg = _mini_cfg()
    kwargs: dict[str, object] = dict(
        B=1,
        text_tokens=4,
        vision_tokens=0,
        backwardpass_ratio=2.0,
        use_activation_checkpointing=True,
    )
    unsharded = compute_omni_mot_flops_per_batch(cfg, **kwargs)  # type: ignore[arg-type]
    sharded = compute_omni_mot_flops_per_batch(  # type: ignore[arg-type]
        cfg,
        context_parallel_size=context_parallel_size,
        **kwargs,
    )

    assert sharded == unsharded / Decimal(context_parallel_size)


@pytest.mark.L0
def test_context_parallel_keeps_modality_projections_replicated() -> None:
    """CP shards transformer work but not the pre/post-transformer vision projections."""
    cfg = _mini_cfg()
    batch_size = 1
    vision_tokens = 4
    backwardpass_ratio = 2.0
    patch_latent_dim = cfg.latent_patch_size**2 * cfg.latent_channel_size
    embedding_flops = Decimal(
        4 * batch_size * vision_tokens * patch_latent_dim * cfg.hidden_size
        + 2 * batch_size * cfg.frequency_embedding_size * cfg.hidden_size
        + 2 * batch_size * cfg.hidden_size * cfg.hidden_size
    )
    kwargs: dict[str, object] = dict(
        B=batch_size,
        text_tokens=4,
        vision_tokens=vision_tokens,
        freeze_und=True,
        backwardpass_ratio=backwardpass_ratio,
        use_activation_checkpointing=True,
    )
    unsharded = compute_omni_mot_flops_per_batch(cfg, **kwargs)  # type: ignore[arg-type]
    sharded = compute_omni_mot_flops_per_batch(  # type: ignore[arg-type]
        cfg,
        context_parallel_size=4,
        **kwargs,
    )

    replicated_flops = embedding_flops * Decimal(1 + backwardpass_ratio)
    assert sharded == replicated_flops + (unsharded - replicated_flops) / Decimal(4)


@pytest.mark.L0
def test_activation_checkpointing_adds_block_flops() -> None:
    """AC raises the total by exactly total_block_flops.

    With no embedding (vision_tokens=0) the forward pass is:
      fp = block_flops + final_norm
    so  block_flops = fp - final_norm = total(ratio=0) - 5×B×S_und×D.
    """
    cfg = _mini_cfg()
    B, text_tokens = 1, 4
    final_norm = Decimal(5 * B * text_tokens * cfg.hidden_size)  # 160

    total_no_ac = compute_omni_mot_flops_per_batch(
        cfg, B=B, text_tokens=text_tokens, vision_tokens=0, backwardpass_ratio=0.0
    )
    total_ac = compute_omni_mot_flops_per_batch(
        cfg,
        B=B,
        text_tokens=text_tokens,
        vision_tokens=0,
        backwardpass_ratio=0.0,
        use_activation_checkpointing=True,
    )
    expected_block_flops = total_no_ac - final_norm
    assert total_ac - total_no_ac == expected_block_flops


@pytest.mark.L0
def test_freeze_und_with_no_gen_tokens_gives_zero_backward() -> None:
    """When S_gen=0 and freeze_und=True, the backward pass contributes zero FLOPs."""
    cfg = _mini_cfg()
    fp = compute_omni_mot_flops_per_batch(cfg, B=1, text_tokens=4, vision_tokens=0, backwardpass_ratio=0.0)
    total_freeze = compute_omni_mot_flops_per_batch(
        cfg, B=1, text_tokens=4, vision_tokens=0, backwardpass_ratio=2.0, freeze_und=True
    )
    # No gen tokens → gen pathway has zero cost → backward is zero → total = fp
    assert total_freeze == fp


@pytest.mark.L0
def test_freeze_und_with_gen_tokens_reduces_total_vs_full_backward() -> None:
    """freeze_und=True saves backward FLOPs when gen tokens are present."""
    cfg = _mini_cfg()
    kwargs: dict[str, object] = dict(B=1, text_tokens=4, action_tokens=4, action_gen=True, backwardpass_ratio=2.0)
    total_full = compute_omni_mot_flops_per_batch(cfg, freeze_und=False, **kwargs)  # type: ignore[arg-type]
    total_freeze = compute_omni_mot_flops_per_batch(cfg, freeze_und=True, **kwargs)  # type: ignore[arg-type]
    assert total_freeze < total_full


@pytest.mark.L0
def test_moe_layer_uses_different_flops_than_dense() -> None:
    """MoE config produces different MLP FLOPs than the equivalent dense config."""
    dense_cfg = _mini_cfg(use_moe=False)
    moe_cfg = _mini_cfg(
        use_moe=True,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        decoder_sparse_step=1,
    )
    kwargs: dict[str, object] = dict(B=1, text_tokens=4, vision_tokens=0, backwardpass_ratio=0.0)
    total_dense = compute_omni_mot_flops_per_batch(dense_cfg, **kwargs)  # type: ignore[arg-type]
    total_moe = compute_omni_mot_flops_per_batch(moe_cfg, **kwargs)  # type: ignore[arg-type]
    assert total_dense != total_moe


@pytest.mark.L0
def test_text_prediction_adds_lm_head_flops() -> None:
    """predict_text_tokens=True adds 2×B×text_tokens×D×vocab_size to forward FLOPs."""
    cfg_no_pred = _mini_cfg(predict_text_tokens=False)
    cfg_pred = _mini_cfg(predict_text_tokens=True)
    B, text_tokens = 1, 4
    fp_no_pred = compute_omni_mot_flops_per_batch(
        cfg_no_pred, B=B, text_tokens=text_tokens, vision_tokens=0, backwardpass_ratio=0.0
    )
    fp_pred = compute_omni_mot_flops_per_batch(
        cfg_pred, B=B, text_tokens=text_tokens, vision_tokens=0, backwardpass_ratio=0.0
    )
    expected_lm_head = Decimal(2 * B * text_tokens * cfg_pred.hidden_size * cfg_pred.vocab_size)
    assert fp_pred - fp_no_pred == expected_lm_head


# ---------------------------------------------------------------------------
# qwen3_vl
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_attention_bias_controls_qkvo_projection_bias_terms() -> None:
    seq_len, hidden_size, num_heads, num_kv_heads, head_dim = 3, 8, 2, 1, 4

    without_bias = compute_attention_flops(
        seq_len=seq_len,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        has_bias=False,
    )
    with_bias = compute_attention_flops(
        seq_len=seq_len,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        has_bias=True,
    )

    expected_bias_delta = (
        seq_len * num_heads * head_dim  # Q bias
        + seq_len * num_kv_heads * head_dim  # K bias
        + seq_len * num_kv_heads * head_dim  # V bias
        + seq_len * hidden_size  # O bias
    )
    assert with_bias - without_bias == expected_bias_delta


@pytest.mark.L0
def test_text_decoder_qk_norm_counts_query_and_kv_heads_for_gqa() -> None:
    total_tokens, hidden_size, intermediate_size = 3, 8, 16
    num_attention_heads, num_key_value_heads, head_dim = 2, 1, 4

    actual = compute_text_decoder_flops(
        total_tokens=total_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        num_text_layers=1,
        head_dim=head_dim,
        is_causal=False,
        attention_bias=False,
    )

    expected = (
        compute_attention_flops(
            seq_len=total_tokens,
            hidden_size=hidden_size,
            num_heads=num_attention_heads,
            num_kv_heads=num_key_value_heads,
            head_dim=head_dim,
            is_causal=False,
            has_bias=False,
        )
        + compute_mlp_flops(total_tokens, hidden_size, intermediate_size, use_swiglu=True)
        + 2 * compute_layernorm_flops(total_tokens, hidden_size)
        + compute_layernorm_flops(total_tokens * (num_attention_heads + num_key_value_heads), head_dim)
    )
    assert actual == expected


@pytest.mark.L0
def test_qwen3vl_flops_from_config_reads_attention_bias() -> None:
    text_cfg = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        attention_bias=False,
    )
    vision_cfg = SimpleNamespace(depth=0, hidden_size=4, intermediate_size=8, num_heads=1, spatial_merge_size=2)
    config = SimpleNamespace(text_config=text_cfg, vision_config=vision_cfg)

    kwargs = dict(total_tokens=5, visual_tokens=1, num_patches=None, is_causal=False)
    from_config = compute_qwen3vl_flops_from_config(config=config, **kwargs)  # type: ignore[arg-type]
    direct_false = compute_qwen3vl_flops(
        num_text_layers=1,
        num_vision_layers=0,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        vision_hidden_size=4,
        vision_intermediate_size=8,
        vision_num_heads=1,
        vocab_size=32,
        head_dim=4,
        spatial_merge_size=2,
        attention_bias=False,
        **kwargs,  # type: ignore[arg-type]
    )
    direct_true = compute_qwen3vl_flops(
        num_text_layers=1,
        num_vision_layers=0,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        vision_hidden_size=4,
        vision_intermediate_size=8,
        vision_num_heads=1,
        vocab_size=32,
        head_dim=4,
        spatial_merge_size=2,
        attention_bias=True,
        **kwargs,  # type: ignore[arg-type]
    )

    assert from_config == direct_false
    assert from_config["total_flops"] < direct_true["total_flops"]


# ---------------------------------------------------------------------------
# gen_moe_shared_expert
# ---------------------------------------------------------------------------


def _make_shared_expert_cfg(
    *,
    shared_expert: bool,
    shared_expert_scale: int = 1,
    use_moe: bool = True,
) -> OmniMoTModelDescriptor:
    return get_omni_mot_model_descriptor(
        hidden_size=8,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=16,
        use_moe=use_moe,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=4,
        decoder_sparse_step=2,
        mlp_only_layers=[],
        gen_moe_shared_expert=shared_expert,
        gen_moe_shared_expert_intermediate_scale=shared_expert_scale,
    )


def _compute_shared_expert(
    cfg: OmniMoTModelDescriptor,
    *,
    backwardpass_ratio: float = 0.0,
    freeze_und: bool = False,
    action_gen: bool = True,
    use_activation_checkpointing: bool = False,
) -> Decimal:
    return compute_omni_mot_flops_per_batch(
        cfg=cfg,
        B=2,
        text_tokens=5,
        vision_tokens=0,
        action_tokens=7,
        vision_gen=False,
        action_gen=action_gen,
        freeze_und=freeze_und,
        backwardpass_ratio=backwardpass_ratio,
        use_activation_checkpointing=use_activation_checkpointing,
    )


def _expected_shared_expert_forward_flops(scale: int = 1) -> Decimal:
    # Shared expert uses SwiGLU matmuls only (gate+up+down), omitting activation/adds.
    batch_size = 2
    gen_tokens = 7
    hidden_size = 8
    shared_intermediate_size = 4 * scale
    num_moe_layers = 2
    return Decimal(num_moe_layers * 6 * batch_size * gen_tokens * hidden_size * shared_intermediate_size)


@pytest.mark.L0
def test_shared_expert_adds_gen_only_swiglu_flops() -> None:
    disabled = _compute_shared_expert(_make_shared_expert_cfg(shared_expert=False))
    enabled = _compute_shared_expert(_make_shared_expert_cfg(shared_expert=True))

    assert enabled - disabled == _expected_shared_expert_forward_flops()


@pytest.mark.L0
def test_shared_expert_intermediate_scale_scales_flops_linearly() -> None:
    baseline = _compute_shared_expert(_make_shared_expert_cfg(shared_expert=False))
    scale_one_delta = _compute_shared_expert(_make_shared_expert_cfg(shared_expert=True)) - baseline
    scale_two_delta = (
        _compute_shared_expert(_make_shared_expert_cfg(shared_expert=True, shared_expert_scale=2)) - baseline
    )

    assert scale_two_delta == 2 * scale_one_delta


@pytest.mark.L0
@pytest.mark.parametrize(
    ("use_moe", "action_gen"),
    [
        (False, True),
        (True, False),
    ],
)
def test_shared_expert_is_ignored_without_moe_layers_or_gen_tokens(use_moe: bool, action_gen: bool) -> None:
    disabled = _compute_shared_expert(
        _make_shared_expert_cfg(shared_expert=False, use_moe=use_moe), action_gen=action_gen
    )
    enabled = _compute_shared_expert(
        _make_shared_expert_cfg(shared_expert=True, use_moe=use_moe), action_gen=action_gen
    )

    assert enabled == disabled


@pytest.mark.L0
def test_shared_expert_is_included_in_frozen_und_backward_and_recomputation() -> None:
    disabled = _make_shared_expert_cfg(shared_expert=False)
    enabled = _make_shared_expert_cfg(shared_expert=True)
    expected_forward_delta = _expected_shared_expert_forward_flops()

    frozen_und_delta = _compute_shared_expert(
        enabled, backwardpass_ratio=2.0, freeze_und=True
    ) - _compute_shared_expert(
        disabled,
        backwardpass_ratio=2.0,
        freeze_und=True,
    )
    checkpointed_delta = _compute_shared_expert(enabled, use_activation_checkpointing=True) - _compute_shared_expert(
        disabled,
        use_activation_checkpointing=True,
    )

    assert frozen_und_delta == 3 * expected_forward_delta
    assert checkpointed_delta == 2 * expected_forward_delta


# ---------------------------------------------------------------------------
# Inference with cached understanding K/V (reasoner_kv_cached)
# ---------------------------------------------------------------------------


def _forward_flops(cfg: object, **kwargs: object) -> Decimal:
    return compute_omni_mot_flops_per_batch(
        cfg=cfg,  # type: ignore[arg-type]
        B=1,
        backwardpass_ratio=0.0,
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.L0
def test_und_kv_cached_counts_only_gen_work_and_gen_attention_to_cached_keys() -> None:
    cfg = _mini_cfg()
    text, gen = 6, 10
    cached = _forward_flops(cfg, text_tokens=text, vision_tokens=gen, reasoner_kv_cached=True)
    gen_only = _forward_flops(cfg, text_tokens=0, vision_tokens=gen)

    # One layer, 2 heads, head_dim 4: QK^T + AV is 4*H*d per (query, key) pair; softmax adds 5*H.
    attn_to_cached_keys = Decimal((4 * 2 * 4 + 5 * 2) * gen * text)
    assert cached - gen_only == attn_to_cached_keys


@pytest.mark.L0
def test_und_kv_cached_is_cheaper_than_a_full_forward_but_keeps_cached_key_attention() -> None:
    cfg = _mini_cfg()
    full = _forward_flops(cfg, text_tokens=6, vision_tokens=10)
    cached = _forward_flops(cfg, text_tokens=6, vision_tokens=10, reasoner_kv_cached=True)
    no_text = _forward_flops(cfg, text_tokens=0, vision_tokens=10)
    assert no_text < cached < full


@pytest.mark.L0
def test_und_kv_cached_packed_split_lens_match_uniform_single_sample() -> None:
    cfg = _mini_cfg()
    uniform = _forward_flops(cfg, text_tokens=6, vision_tokens=10, reasoner_kv_cached=True)
    packed = _forward_flops(
        cfg,
        text_tokens=6,
        vision_tokens=10,
        split_lens=[6, 10],
        attn_modes=["causal", "full"],
        reasoner_kv_cached=True,
    )
    assert packed == uniform


@pytest.mark.L0
def test_und_kv_cached_drops_text_prediction_head() -> None:
    cfg = _mini_cfg(predict_text_tokens=True)
    with_head = _forward_flops(cfg, text_tokens=6, vision_tokens=10)
    without_head = _forward_flops(_mini_cfg(predict_text_tokens=False), text_tokens=6, vision_tokens=10)
    assert with_head > without_head
    cached_with_head = _forward_flops(cfg, text_tokens=6, vision_tokens=10, reasoner_kv_cached=True)
    cached_without_head = _forward_flops(
        _mini_cfg(predict_text_tokens=False), text_tokens=6, vision_tokens=10, reasoner_kv_cached=True
    )
    assert cached_with_head == cached_without_head


@pytest.mark.L0
def test_und_kv_cached_rejects_backward_accounting() -> None:
    with pytest.raises(ValueError, match="reasoner_kv_cached"):
        compute_omni_mot_flops_per_batch(
            cfg=_mini_cfg(), B=1, text_tokens=6, vision_tokens=10, backwardpass_ratio=2.0, reasoner_kv_cached=True
        )


@pytest.mark.L0
def test_und_kv_cached_default_leaves_training_flops_unchanged() -> None:
    cfg = _mini_cfg()
    default = compute_omni_mot_flops_per_batch(cfg=cfg, B=1, text_tokens=6, vision_tokens=10)
    explicit = compute_omni_mot_flops_per_batch(cfg=cfg, B=1, text_tokens=6, vision_tokens=10, reasoner_kv_cached=False)
    assert default == explicit


@pytest.mark.L0
def test_local_projection_ownership_divides_projections_by_cp_but_not_timestep_mlp() -> None:
    cfg = _mini_cfg()
    patch_latent_dim = cfg.latent_patch_size**2 * cfg.latent_channel_size
    projections = Decimal(4 * 10 * patch_latent_dim * cfg.hidden_size)
    kwargs: dict[str, object] = dict(text_tokens=6, vision_tokens=10, context_parallel_size=4)
    replicated = _forward_flops(cfg, **kwargs)
    local = _forward_flops(cfg, local_projection_ownership=True, **kwargs)
    assert replicated - local == projections * Decimal(3) / Decimal(4)


@pytest.mark.L0
def test_local_projection_ownership_is_a_no_op_without_context_parallelism() -> None:
    cfg = _mini_cfg()
    kwargs: dict[str, object] = dict(text_tokens=6, vision_tokens=10)
    assert _forward_flops(cfg, local_projection_ownership=True, **kwargs) == _forward_flops(cfg, **kwargs)


@pytest.mark.L0
def test_local_projection_ownership_rejects_backward_accounting() -> None:
    with pytest.raises(ValueError, match="local_projection_ownership"):
        compute_omni_mot_flops_per_batch(
            cfg=_mini_cfg(),
            B=1,
            text_tokens=6,
            vision_tokens=10,
            backwardpass_ratio=2.0,
            context_parallel_size=2,
            local_projection_ownership=True,
        )


@pytest.mark.L0
def test_pred_tokens_charge_output_projection_only_for_noisy_rows() -> None:
    cfg = _mini_cfg()
    patch_latent_dim = cfg.latent_patch_size**2 * cfg.latent_channel_size
    kwargs: dict[str, object] = dict(text_tokens=6, vision_tokens=10)
    all_rows = _forward_flops(cfg, **kwargs)
    noisy_only = _forward_flops(cfg, vision_pred_tokens=6, **kwargs)
    # Four conditioning rows are not projected back to latents: 2 * D * patch_dim FLOPs per row.
    assert all_rows - noisy_only == Decimal(2 * 4 * cfg.hidden_size * patch_latent_dim)
    assert _forward_flops(cfg, vision_pred_tokens=10, **kwargs) == all_rows


@pytest.mark.L0
def test_pred_tokens_reject_backward_accounting() -> None:
    with pytest.raises(ValueError, match="pred_tokens"):
        compute_omni_mot_flops_per_batch(
            cfg=_mini_cfg(), B=1, text_tokens=6, vision_tokens=10, backwardpass_ratio=2.0, vision_pred_tokens=6
        )


@pytest.mark.L0
@pytest.mark.parametrize("reasoner_kv_cached", [False, True])
@pytest.mark.parametrize("context_parallel_size", [1, 2])
def test_breakdown_sums_to_the_forward_total_and_leaves_it_unchanged(
    reasoner_kv_cached: bool, context_parallel_size: int
) -> None:
    cfg = _mini_cfg(
        num_hidden_layers=2,
        use_moe=True,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        predict_text_tokens=True,
        gen_moe_shared_expert=True,
        gen_moe_top_k=1,
    )
    kwargs: dict[str, object] = dict(
        text_tokens=6,
        vision_tokens=10,
        vision_pred_tokens=8,
        reasoner_kv_cached=reasoner_kv_cached,
        context_parallel_size=context_parallel_size,
        local_projection_ownership=True,
    )
    breakdown: dict[str, Decimal] = {}
    total = _forward_flops(cfg, breakdown=breakdown, **kwargs)

    assert total == _forward_flops(cfg, **kwargs)
    assert set(breakdown) == {"reasoner", "generator_gemm", "generator_attention", "generator_norms"}
    assert sum(breakdown.values()) == total
    # Cached text K/V: the reasoner pathway computes nothing; the generation tokens still attend to it.
    assert (breakdown["reasoner"] == 0) == reasoner_kv_cached
    assert breakdown["generator_attention"] > 0


@pytest.mark.L0
def test_breakdown_rejects_backward_accounting() -> None:
    with pytest.raises(ValueError, match="breakdown"):
        compute_omni_mot_flops_per_batch(
            cfg=_mini_cfg(), B=1, text_tokens=6, vision_tokens=10, backwardpass_ratio=2.0, breakdown={}
        )


@pytest.mark.L0
def test_generator_kv_heads_change_only_the_generator_projections_and_k_norm() -> None:
    wide: dict[str, object] = dict(num_attention_heads=64, num_key_value_heads=4)
    text_only = _mini_cfg(**wide)
    generator_wide = _mini_cfg(gen_num_key_value_heads=64, **wide)
    kwargs: dict[str, object] = dict(text_tokens=6, vision_tokens=10)

    assert text_only.gen_kv_heads == 4  # unset follows the text count
    assert _forward_flops(_mini_cfg(gen_num_key_value_heads=4, **wide), **kwargs) == _forward_flops(text_only, **kwargs)

    d_model, d_head, gen_rows = text_only.hidden_size, text_only.head_dim, 10
    extra_kv_dim = (64 - 4) * d_head
    expected = 2 * compute_linear_flops(d_model, extra_kv_dim, gen_rows, has_bias=False) + (
        compute_layernorm_flops(gen_rows * 64, d_head) - compute_layernorm_flops(gen_rows * 4, d_head)
    )
    assert _forward_flops(generator_wide, **kwargs) - _forward_flops(text_only, **kwargs) == Decimal(expected)


def test_timestep_embedding_rows_replace_the_one_row_per_modality_count_and_split_across_context_parallel() -> None:
    cfg = _mini_cfg()
    per_row = Decimal(
        2 * cfg.frequency_embedding_size * cfg.hidden_size + 2 * cfg.hidden_size * cfg.hidden_size  # type: ignore[attr-defined]
    )
    kwargs: dict[str, object] = dict(
        B=1,
        text_tokens=4,
        vision_tokens=8,
        backwardpass_ratio=0.0,
        local_projection_ownership=True,
    )

    shared = compute_omni_mot_flops_per_batch(cfg, **kwargs)  # type: ignore[arg-type]
    explicit_one_rank = compute_omni_mot_flops_per_batch(cfg, timestep_embedding_rows=8, **kwargs)  # type: ignore[arg-type]
    explicit_four_ranks = compute_omni_mot_flops_per_batch(  # type: ignore[arg-type]
        cfg, timestep_embedding_rows=8, context_parallel_size=4, **kwargs
    )
    four_ranks_shared = compute_omni_mot_flops_per_batch(cfg, context_parallel_size=4, **kwargs)  # type: ignore[arg-type]

    # One vision modality: the default charges one timestep row.
    assert explicit_one_rank - shared == (8 - 1) * per_row
    # Each of four ranks embeds the 8 / 4 rows it owns; the transformer shrinks the same way in both runs.
    assert explicit_four_ranks - four_ranks_shared == (Decimal(8) / 4 - 1) * per_row


def test_timestep_embedding_rows_are_rejected_for_a_training_estimate() -> None:
    with pytest.raises(ValueError, match="inference-only"):
        compute_omni_mot_flops_per_batch(_mini_cfg(), B=1, vision_tokens=4, timestep_embedding_rows=4)  # type: ignore[arg-type]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""``parallelize_vlm`` partition of ``models/vlm_model_test.py`` (RF-023-VLM, OWNERSHIP_MAP M-1.18).

The reduce-dtype, activation-checkpointing and compile originals exercise only the moved
parallelization functions. The freeze, audio-encoder and checkpoint originals that build
``VLMModel`` stubs remain with the reasoner pipeline migration.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, CheckpointWrapper

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig

from cosmos_framework.model.reasoner.parallelize import (
    _compile_kwargs,
    _qwen_decoder_checkpoint_forward,
    _qwen_vision_checkpoint_forward,
    _resolve_reduce_dtype,
    apply_ac,
    apply_compile,
)



@pytest.mark.L0
@pytest.mark.CPU
def test_reduce_dtype_defaults_to_master_dtype() -> None:
    """fsdp_reduce_dtype=None must preserve the pre-existing behavior exactly."""
    assert _resolve_reduce_dtype(ParallelismConfig()) == torch.float32
    assert _resolve_reduce_dtype(ParallelismConfig(fsdp_master_dtype="bfloat16")) == torch.bfloat16


@pytest.mark.L0
@pytest.mark.CPU
def test_reduce_dtype_override_is_independent_of_master_dtype() -> None:
    """The point of the field: reduce in bf16 while the master copy stays fp32."""
    config = ParallelismConfig(fsdp_reduce_dtype="bfloat16")
    assert config.fsdp_master_dtype == "float32", "the override must not move the master dtype"
    assert _resolve_reduce_dtype(config) == torch.bfloat16
    # And the reverse pairing, so the resolution is not silently clamped to the master.
    assert _resolve_reduce_dtype(ParallelismConfig(fsdp_master_dtype="bfloat16", fsdp_reduce_dtype="float32")) == (
        torch.float32
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_reduce_dtype_rejects_unknown_precision_name() -> None:
    with pytest.raises(KeyError):
        _resolve_reduce_dtype(ParallelismConfig(fsdp_reduce_dtype="fp8"))




class _FakeBlock(nn.Module):
    """Stand-in for a repeated transformer block."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).relu()


class _FakeBackbone(nn.Module):
    """The ``_no_split_modules`` shape every VLM family shares: repeated blocks in a
    ``ModuleList``, whose attribute names are the stringified indices."""

    _no_split_modules = ["_FakeBlock"]

    def __init__(self, num_blocks: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_FakeBlock() for _ in range(num_blocks))


class _FakeNestedBackbone(nn.Module):
    """Two towers of blocks (Qwen3-VL's decoder layers + ``visual.blocks``), so the
    collection is exercised below the root as well as at it."""

    _no_split_modules = ["_FakeBlock"]

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_FakeBlock() for _ in range(2))
        self.visual = _FakeBackbone(num_blocks=3)


class Qwen3VLMoeVisionBlock(_FakeBlock):
    """Small vision block with the real Qwen MoE type name used by the compile pass."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [N,D], returns [N,D]
        return self.linear(x).relu()  # [N,D]


class Qwen3VLMoeTextDecoderLayer(_FakeBlock):
    """Small decoder block with the real Qwen MoE type name used by the compile pass."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B,T,D], returns [B,T,D]
        return self.linear(x).relu()  # [B,T,D]




class _FakeQwen3OmniAudioAttention(nn.Module):
    config: SimpleNamespace
    num_heads: int
    attention_dropout: float
    scaling: float
    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module
    out_proj: nn.Module
    _cosmos_compile_max_seqlen: int

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="flash_attention_2", n_window=50, n_window_infer=800)
        self.num_heads = 2
        self.attention_dropout = 0.0
        self.scaling = 0.5
        self.q_proj = nn.Identity()
        self.k_proj = nn.Identity()
        self.v_proj = nn.Identity()
        self.out_proj = nn.Identity()

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:  # [N,D], [S+1] -> [N,D]
        raise AssertionError("Audio attention forward was not patched")


class Qwen3OmniMoeAudioEncoderLayer(_FakeBlock):
    """Small audio block with the HF type name used by the compile pass."""

    self_attn: _FakeQwen3OmniAudioAttention

    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _FakeQwen3OmniAudioAttention()


class _FakeAudioAndDecoderBackbone(nn.Module):
    _no_split_modules: list[str] = ["Qwen3OmniMoeAudioEncoderLayer", "Qwen3VLMoeTextDecoderLayer"]
    layers: nn.ModuleList

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Qwen3OmniMoeAudioEncoderLayer(), Qwen3VLMoeTextDecoderLayer()])


class _FakeQwenVision(nn.Module):
    blocks: nn.ModuleList

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Qwen3VLMoeVisionBlock() for _ in range(2))


class _FakeQwenMoEBackbone(nn.Module):
    _no_split_modules: list[str] = ["Qwen3VLMoeVisionBlock", "Qwen3VLMoeTextDecoderLayer"]
    layers: nn.ModuleList
    visual: _FakeQwenVision

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Qwen3VLMoeTextDecoderLayer() for _ in range(2))
        self.visual = _FakeQwenVision()




class _FakeUndiscoverableBackbone(nn.Module):
    """No ``_no_split_modules`` anywhere in the tree, so nothing is discoverable."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(2))


class _FakeSubModelBackbone(nn.Module):
    """Nemotron-3-Dense-VL shape: ``_no_split_modules`` is declared on the nested vision
    sub-model, not on the root the towers are assembled into."""

    def __init__(self) -> None:
        super().__init__()
        self.vision = _FakeBackbone(num_blocks=2)
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(2))


class _FakeEmbeddings(nn.Module):
    """Singleton of the kind HF's ``_no_split_modules`` legitimately names, e.g.
    ``Siglip2VisionEmbeddings``: registered as a plain attribute, not one of a repeated stack."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)


class _FakeVisionSubModel(nn.Module):
    """``Siglip2VisionTransformer``'s real three-name declaration: repeated encoder layers
    named alongside a singleton embeddings module and a pooling head this tree never
    instantiates. Only the layers are blocks."""

    _no_split_modules = ["_FakeEmbeddings", "_FakeBlock", "_FakeMissingPoolingHead"]

    def __init__(self) -> None:
        super().__init__()
        self.embeddings = _FakeEmbeddings()
        self.layers = nn.ModuleList(_FakeBlock() for _ in range(2))


class _FakeCompositeBackbone(nn.Module):
    """Cosmos3Edge shape: a clean root declaration naming only repeated layer types, composed
    with a vision sub-model whose own declaration also names singletons."""

    _no_split_modules = ["_FakeBlock"]

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_FakeBlock() for _ in range(2))
        self.visual = _FakeVisionSubModel()


class _FakeHFModel:
    """HFModel stub exposing the one member the parallelize_vlm passes touch."""

    def __init__(self, backbone: nn.Module) -> None:
        self.model = backbone


def _fake_hf_model(num_blocks: int = 2) -> _FakeHFModel:
    return _FakeHFModel(_FakeBackbone(num_blocks))


def _ac_config(mode: str) -> ActivationCheckpointingConfig:
    return ActivationCheckpointingConfig(mode=mode)


def _modules(slots) -> list[nn.Module]:
    """Drop the (parent, attr_name) bookkeeping from the block slots the passes thread."""
    return [module for _, _, module in slots]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["full", "selective"])
def test_apply_ac_swaps_each_block_for_a_checkpoint_wrapper(mode: str) -> None:
    model = _fake_hf_model()
    original = list(model.model.layers)

    blocks = _modules(apply_ac(model, _ac_config(mode)))

    assert [type(b).__name__ for b in blocks] == ["CheckpointWrapper"] * 2
    # Re-registered in place, so the tree keeps its shape and the wrappers ARE the layers.
    assert list(model.model.layers) == blocks
    assert [b._checkpoint_wrapped_module for b in blocks] == original
    # Non-reentrant is required beyond compile: the MoE load-balancing stash leaves the
    # block's forward as a side channel and only stays grad-connected under
    # use_reentrant=False.
    assert all(b.checkpoint_impl is CheckpointImpl.NO_REENTRANT for b in blocks)


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_ac_keeps_state_dict_keys_stable() -> None:
    """The wrapper must be invisible to checkpointing.

    ``CheckpointWrapper`` strips ``_checkpoint_wrapped_module.`` in a state_dict hook. If it
    did not, DCP save/resume key sets would diverge from the prod checkpoint the moment AC
    was toggled.
    """
    model = _fake_hf_model()
    before = set(model.model.state_dict().keys())

    apply_ac(model, _ac_config("full"))

    assert set(model.model.state_dict().keys()) == before


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_ac_recomputes_the_block_forward() -> None:
    model = _fake_hf_model(num_blocks=1)
    apply_ac(model, _ac_config("full"))
    wrapper = model.model.layers[0]

    forward_calls = 0
    inner_forward = wrapper._checkpoint_wrapped_module.forward

    def counting_forward(x: torch.Tensor) -> torch.Tensor:
        nonlocal forward_calls
        forward_calls += 1
        return inner_forward(x)

    wrapper._checkpoint_wrapped_module.forward = counting_forward

    out = wrapper(torch.randn(3, 4, requires_grad=True))
    assert forward_calls == 1
    out.sum().backward()
    assert forward_calls == 2, "backward must recompute the checkpointed forward"


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_ac_collects_nested_towers() -> None:
    """Both the decoder layers and the vision blocks must be wrapped."""
    model = _FakeHFModel(_FakeNestedBackbone())

    blocks = _modules(apply_ac(model, _ac_config("full")))

    assert len(blocks) == 5
    assert all(type(b).__name__ == "CheckpointWrapper" for b in model.model.layers)
    assert all(type(b).__name__ == "CheckpointWrapper" for b in model.model.visual.layers)


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_ac_finds_blocks_declared_on_a_sub_model() -> None:
    """``_no_split_modules`` must be unioned over the whole tree, as HF's
    ``_get_no_split_modules`` does.

    Nemotron-3-Dense-VL declares it only on its nested ``Siglip2VisionTransformer``; a
    root-only lookup would discover nothing and raise instead of checkpointing.
    """
    model = _FakeHFModel(_FakeSubModelBackbone())

    blocks = _modules(apply_ac(model, _ac_config("full")))

    assert len(blocks) == 2
    assert all(type(b).__name__ == "CheckpointWrapper" for b in model.model.vision.layers)
    # The plain Linear tower declares nothing, so it is left alone.
    assert all(type(b).__name__ == "Linear" for b in model.model.layers)


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_ac_skips_singletons_named_in_no_split_modules() -> None:
    """A name match is not enough: only ``nn.ModuleList`` children are blocks.

    ``Siglip2VisionTransformer`` names ``Siglip2VisionEmbeddings`` and
    ``Siglip2MultiheadAttentionPoolingHead`` beside its encoder layer, because HF's attribute
    means "do not split these across devices". Wrapping the embeddings singleton would
    recompute and compile it for nothing, and ``fully_shard``-ing it breaks the parent, which
    reads ``self.embeddings.position_embedding.weight`` after the child has resharded.
    """
    model = _FakeHFModel(_FakeVisionSubModel())

    blocks = _modules(apply_ac(model, _ac_config("full")))

    assert len(blocks) == 2
    assert all(type(b).__name__ == "CheckpointWrapper" for b in model.model.layers)
    # Named in _no_split_modules but a plain attribute, so it stays untouched.
    assert type(model.model.embeddings).__name__ == "_FakeEmbeddings"


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_ac_collects_only_repeated_layers_across_a_composite_root() -> None:
    """Cosmos3Edge shape: a clean root declaration composed with a vision sub-model that also
    names singletons. The union must pick up both towers' layers and neither singleton."""
    model = _FakeHFModel(_FakeCompositeBackbone())

    blocks = _modules(apply_ac(model, _ac_config("full")))

    assert len(blocks) == 4
    assert all(type(b).__name__ == "CheckpointWrapper" for b in model.model.layers)
    assert all(type(b).__name__ == "CheckpointWrapper" for b in model.model.visual.layers)
    assert type(model.model.visual.embeddings).__name__ == "_FakeEmbeddings"


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_ac_mode_none_returns_the_raw_blocks() -> None:
    model = _fake_hf_model()
    original = list(model.model.layers)

    blocks = _modules(apply_ac(model, _ac_config("none")))

    assert blocks == original
    assert list(model.model.layers) == original


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["full", "selective", "none"])
def test_apply_ac_raises_when_no_blocks_are_discoverable(mode: str) -> None:
    """Fail loudly rather than train uncheckpointed and OOM mid-run.

    ``none`` is included deliberately: the check runs before the mode gate, because a model
    with no discoverable blocks is equally broken for the two passes downstream — nothing to
    compile, and FSDP sharding the root as one flat parameter group.
    """
    model = _FakeHFModel(_FakeUndiscoverableBackbone())

    with pytest.raises(ValueError, match="No repeated blocks"):
        apply_ac(model, _ac_config(mode))


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_wraps_the_checkpoint_wrapper_not_the_inner_block() -> None:
    """The compiled unit must be the checkpoint wrapper, so ``checkpoint`` lands INSIDE the
    traced region.

    Compiling the inner block instead puts compile inside the checkpoint, which makes the
    eager checkpoint compare its saved tensors against a separately traced recompute and
    raises ``CheckpointError: Recomputed values ... have different metadata`` (bfloat16
    saved vs float32 recomputed in the Qwen3-VL vision blocks).
    """
    model = _fake_hf_model()

    ac_slots = apply_ac(model, _ac_config("full"))
    wrappers = _modules(ac_slots)
    compiled = _modules(apply_compile(ac_slots, CompileConfig(enabled=True)))

    assert [type(m).__name__ for m in compiled] == ["OptimizedModule"] * 2
    # Registered in the tree, so FSDP shards the compiled module and its hooks stay outside.
    assert list(model.model.layers) == compiled
    assert [m._orig_mod for m in compiled] == wrappers


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_wraps_qwen3_omni_audio_encoder_and_decoder() -> None:
    model = _FakeHFModel(_FakeAudioAndDecoderBackbone())
    slots = apply_ac(model, _ac_config("full"))
    audio_checkpoint = model.model.layers[0]

    # A changed HF output length must change the bound even if convolution geometry is unchanged.
    reported_lengths = torch.tensor([17])  # [1]
    with (
        patch(
            "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe._get_feat_extract_output_lengths",
            return_value=reported_lengths,
        ) as output_lengths_mock,
        patch(
            "cosmos_framework.model.reasoner.parallelize.torch.compile", wraps=torch.compile
        ) as compile_mock,
    ):
        apply_compile(slots, CompileConfig(enabled=True))

    assert output_lengths_mock.call_count == 1
    assert output_lengths_mock.call_args.args[0].tolist() == [100]
    assert isinstance(audio_checkpoint, CheckpointWrapper)
    assert type(model.model.layers[0]).__name__ == "OptimizedModule"
    assert model.model.layers[0]._orig_mod is audio_checkpoint
    assert type(model.model.layers[1]).__name__ == "OptimizedModule"
    assert compile_mock.call_count == 2
    assert compile_mock.call_args_list[0].kwargs["fullgraph"] is True
    assert audio_checkpoint._checkpoint_wrapped_module.self_attn._cosmos_compile_max_seqlen == 136


@pytest.mark.L0
@pytest.mark.CPU
def test_compiled_qwen3_omni_audio_attention_forwards_packed_boundaries() -> None:
    model = _FakeHFModel(_FakeAudioAndDecoderBackbone())
    apply_compile(apply_ac(model, _ac_config("full")), CompileConfig(enabled=True))
    audio_checkpoint = model.model.layers[0]._orig_mod
    attention = audio_checkpoint._checkpoint_wrapped_module.self_attn
    hidden_states = torch.arange(12, dtype=torch.float32).reshape(3, 4)  # [N,D]
    cu_seqlens = torch.tensor([0, 1, 3], dtype=torch.int32)  # [S+1]

    def fake_flash_attention(
        module: nn.Module,
        query_states: torch.Tensor,  # [1,H,N,D_head]
        key_states: torch.Tensor,  # [1,H,N,D_head]
        value_states: torch.Tensor,  # [1,H,N,D_head]
        **kwargs: object,
    ) -> tuple[torch.Tensor, None]:  # [1,N,H,D_head], None
        assert module is attention
        assert query_states.shape == key_states.shape == value_states.shape == (1, 2, 3, 2)
        assert getattr(query_states, "_dynamo_static_indices", set()) == {1, 3}
        assert kwargs["cu_seq_lens_q"] is cu_seqlens
        assert kwargs["cu_seq_lens_k"] is cu_seqlens
        assert kwargs["max_length_q"] == kwargs["max_length_k"] == 104
        assert kwargs["is_causal"] is False
        return (query_states + key_states + value_states).transpose(1, 2), None  # [1,N,H,D_head]

    with patch(
        "cosmos_framework.model.reasoner.parallelize.ALL_ATTENTION_FUNCTIONS",
        {"flash_attention_2": fake_flash_attention},
    ):
        actual = attention(hidden_states, cu_seqlens)  # [N,D]

    torch.testing.assert_close(actual, 3 * hidden_states)


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen_vision_and_decoder_compile_with_distinct_checkpoint_forwards() -> None:
    model = _FakeHFModel(_FakeQwenMoEBackbone())
    slots = apply_ac(model, _ac_config("full"))
    assert model.model.visual.blocks[0].forward.__func__ is CheckpointWrapper.forward
    assert model.model.layers[0].forward.__func__ is CheckpointWrapper.forward

    # Exercise real Dynamo with a cheap backend while retaining the production
    # checkpoint -> compile nesting and both tower input ranks.
    with patch(
        "cosmos_framework.model.reasoner.parallelize._compile_kwargs",
        return_value={"fullgraph": False, "dynamic": True, "backend": "eager", "options": None},
    ):
        apply_compile(slots, CompileConfig(enabled=True))

    vision = [block._orig_mod for block in model.model.visual.blocks]
    decoder = [block._orig_mod for block in model.model.layers]
    assert vision[0].forward.__func__.__code__ is vision[1].forward.__func__.__code__
    assert decoder[0].forward.__func__.__code__ is decoder[1].forward.__func__.__code__
    assert vision[0].forward.__func__.__code__ is not decoder[0].forward.__func__.__code__
    assert set(vision[0].state_dict()) == set(vision[0]._checkpoint_wrapped_module.state_dict())

    patches = torch.randn(5, 4, requires_grad=True)  # [N,D]
    tokens = torch.randn(1, 7, 4, requires_grad=True)  # [B,T,D]
    loss = model.model.visual.blocks[0](patches).sum() + model.model.layers[0](tokens).sum()  # []
    loss.backward()
    assert patches.grad is not None
    assert tokens.grad is not None


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_without_ac_wraps_the_raw_blocks() -> None:
    model = _fake_hf_model()
    original = list(model.model.layers)

    slots = apply_ac(model, _ac_config("none"))
    compiled = _modules(apply_compile(slots, CompileConfig(enabled=True)))

    assert [type(m).__name__ for m in compiled] == ["OptimizedModule"] * 2
    assert [m._orig_mod for m in compiled] == original


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_preserves_options_from_saved_configs_without_precision_casts() -> None:
    saved = OmegaConf.create({"compile": vars(CompileConfig(enabled=True, max_autotune_pointwise=True))})
    del saved.compile.emulate_precision_casts

    assert _compile_kwargs(saved.compile)["options"] == {"max_autotune_pointwise": True}
    saved.compile.emulate_precision_casts = True
    assert _compile_kwargs(saved.compile)["options"]["emulate_precision_casts"] is True


@pytest.mark.L0
@pytest.mark.CPU
def test_disabled_compile_compiles_nothing() -> None:
    model = _fake_hf_model()
    original = list(model.model.layers)
    slots = apply_ac(model, _ac_config("none"))

    assert _modules(apply_compile(slots, CompileConfig(enabled=False))) == original
    assert _modules(apply_compile(slots, None)) == original
    assert list(model.model.layers) == original







# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Continuity, learning, conversion and strict resume of persistent complementary K/V."""

from collections import OrderedDict
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.nn import functional as F

from cosmos_framework.checkpoint.dcp import (
    CustomLoadPlanner,
    _checkpoint_precision_kv_conversion,
    _expand_loaded_kv_heads,
    _initialize_loaded_kv_deltas,
    _pop_new_kv_deltas,
    _swap_in_checkpoint_kv_head_shapes,
    _validate_kv_init,
)
from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.model.mot.complementary_kv import (
    ComplementaryKVLinear,
    complementary_basis,
    delta_seed,
)
from cosmos_framework.model.mot.kv_head_expansion import repeat_kv_heads
from cosmos_framework.model.mot.kv_head_expansion_test import (
    _attention,
    _pack,
    _reference_full_attention,
    _text_config,
)
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM
from cosmos_framework.model.mot.sequence_pack import (
    from_und_gen_splits,
    get_gen_seq,
    get_und_seq,
)
from cosmos_framework.model.mot.unified_mot import (
    LayerTypes,
    PackedAttentionMoT,
    Qwen3VLMoeMoTConfig,
    Qwen3VLMoTConfig,
)
from cosmos_framework.parallelism.strategies.mot import apply_ac_to_module
from cosmos_framework.trainer.optimization.aux_optimizer_utils import split_orthogonalizable_params

pytestmark = [pytest.mark.CPU, pytest.mark.L0]


def test_restored_delta_factors_affect_projection() -> None:
    layer = ComplementaryKVLinear(4, 8, head_dim=2, rank=1, delta_lambda=0.5)
    weights = {name: torch.randn_like(value) for name, value in layer.state_dict().items()}
    assert set(weights) == {"weight", "delta_a.weight", "delta_b.weight"}
    layer.load_state_dict(weights, strict=True)
    inputs = torch.randn(3, 4)  # [N,D]
    expected = F.linear(inputs, weights["weight"]) + 0.5 * F.linear(
        F.linear(inputs, weights["delta_b.weight"]), weights["delta_a.weight"]
    )  # [N,H*d]
    torch.testing.assert_close(layer(inputs), expected)


def test_basis_uses_full_row_space_and_numerical_rank() -> None:
    w = torch.randn(8, 24, dtype=torch.float64)
    w[7] = w[0]  # rank deficient: the zero singular direction belongs to the complement
    rng = torch.random.get_rng_state()
    b = complementary_basis(w, heads=4, rank=17, seed=42)
    assert torch.equal(rng, torch.random.get_rng_state())
    torch.testing.assert_close(b @ b.transpose(-1, -2), torch.eye(17, dtype=w.dtype).expand(4, -1, -1))
    torch.testing.assert_close(w @ b.transpose(-1, -2), torch.zeros(4, 8, 17, dtype=w.dtype), atol=1e-12, rtol=0)
    assert not torch.equal(b[0], b[1])
    torch.testing.assert_close(b, complementary_basis(w, 4, 17, 42), rtol=0, atol=0)
    with pytest.raises(ValueError, match="complementary dimension"):
        complementary_basis(w, 4, 18, 42)


def test_full_complement_near_dependent_last_column() -> None:
    # Align one source row with the sum of two random columns up to a small perturbation.
    # QR must normalize that nearly dependent column without losing orthogonality to the source.
    seed = 42
    draws = torch.randn(24, 17, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    w = torch.randn(7, 24, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    w[0] = draws[:, -1] + draws[:, 0] + 1e-6 * w[0]
    b = complementary_basis(w, heads=1, rank=17, seed=seed)[0]
    torch.testing.assert_close(w @ b.T, torch.zeros(7, 17, dtype=w.dtype), atol=1e-12, rtol=0)
    torch.testing.assert_close(b @ b.T, torch.eye(17, dtype=w.dtype), atol=1e-12, rtol=0)


@pytest.mark.parametrize("scale", [0.25, 2.0])
def test_continuity_gradients_and_optimizer_coverage(scale: float) -> None:
    layer = ComplementaryKVLinear(24, 16, head_dim=4, rank=3, delta_lambda=scale).double()
    w = torch.randn(8, 24, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(repeat_kv_heads(w, 4, 2))
        layer.delta_b_weight.copy_(complementary_basis(w, 4, 3, 123).reshape(layer.delta_b_weight.shape))
    x = torch.randn(7, 24, dtype=torch.float64)
    expected = torch.nn.functional.linear(x, layer.weight)
    for training in [True, False]:
        layer.train(training)
        torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    layer(x).square().sum().backward()
    assert layer.weight.grad is not None
    assert layer.delta_a_weight.grad is not None
    assert layer.delta_b_weight.grad is not None
    g = layer.weight.grad
    torch.testing.assert_close(layer.delta_a_weight.grad, scale * g @ layer.delta_b_weight.transpose(-1, -2))
    assert torch.count_nonzero(layer.delta_b_weight.grad) == 0
    assert torch.count_nonzero(layer.delta_a_weight.grad) > 0
    ortho, aux, _ = split_orthogonalizable_params(layer, {id(p) for p in layer.parameters()})
    factors = {id(layer.delta_a_weight), id(layer.delta_b_weight)}
    assert {id(p) for p in ortho} == ({id(layer.weight)} | factors)
    assert {id(p) for p in aux} == set()
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.001, weight_decay=0)
    optimizer.step()
    optimizer.zero_grad()
    layer(x).square().sum().backward()
    assert layer.delta_b_weight.grad is not None
    assert torch.count_nonzero(layer.delta_b_weight.grad) > 0
    assert not torch.equal(layer(x), expected)


@pytest.mark.parametrize("rank,scale", [(0, 1), (25, 1), (2, 0), (2, float("inf"))])
def test_invalid_parameters(rank: int, scale: float) -> None:
    with pytest.raises(ValueError):
        ComplementaryKVLinear(24, 16, head_dim=4, rank=rank, delta_lambda=scale)


def test_dcp_conversion_attention_and_roundtrip(tmp_path: Path) -> None:
    suffix = ".weight"
    gqa = _attention(None)
    delta = PackedAttentionMoT(
        _text_config(),
        layer_idx=0,
        layer_types=LayerTypes("qwen3_vl_dense"),
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
        gen_num_key_value_heads=4,
        gen_kv_delta_rank=3,
        gen_kv_delta_lambda=0.5,
    )
    source = {f"net.{k}": v for k, v in gqa.state_dict().items()}
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path / "gqa")), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path / "gqa"))
    state = {f"net.{k}": v.clone() for k, v in delta.state_dict().items()}
    expanded = _swap_in_checkpoint_kv_head_shapes(state, reader.read_metadata(), [])
    targets = _pop_new_kv_deltas(state, reader.read_metadata(), expanded)
    assert len(targets) == 4
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        state, storage_reader=reader, no_dist=True
    )
    _initialize_loaded_kv_deltas(state, targets, head_dim=8)
    _expand_loaded_kv_heads(state, expanded, delta)
    delta.load_state_dict({k.removeprefix("net."): v for k, v in state.items()}, strict=True)
    for kind in ["k", "v"]:
        b = state[f"net.{kind}_proj_moe_gen.delta_b{suffix}"].reshape(4, 3, 32)
        w = source[f"net.{kind}_proj_moe_gen.weight"]
        torch.testing.assert_close(w @ b.transpose(-1, -2), torch.zeros(4, 16, 3), atol=1e-6, rtol=0)
    setattr(gqa, "dispatch_attention_fn", _reference_full_attention)
    setattr(delta, "dispatch_attention_fn", _reference_full_attention)
    pack = _pack(5, 7)
    cos, sin = torch.randn(12, 8), torch.randn(12, 8)
    positions = (from_und_gen_splits(cos[:5], cos[5:], pack), from_und_gen_splits(sin[:5], sin[5:], pack))
    for training in [True, False]:
        gqa.train(training)
        delta.train(training)
        expected, _ = gqa(pack, object(), positions)
        actual, _ = delta(pack, object(), positions)
        torch.testing.assert_close(get_gen_seq(actual), get_gen_seq(expected))
        torch.testing.assert_close(get_und_seq(actual), get_und_seq(expected))
    # Save learned nonzero deltas; a matching checkpoint must never reinitialize them.
    with torch.no_grad():
        projection = delta.k_proj_moe_gen
        assert isinstance(projection, ComplementaryKVLinear)
        projection.delta_a_weight.normal_()
    state = {f"net.{k}": v.clone() for k, v in delta.state_dict().items()}
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        state, storage_writer=FileSystemWriter(str(tmp_path / "delta")), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path / "delta"))
    restored = {k: torch.zeros_like(v) for k, v in state.items()}
    expanded = _swap_in_checkpoint_kv_head_shapes(restored, reader.read_metadata(), [])
    assert expanded == {}
    assert _pop_new_kv_deltas(restored, reader.read_metadata(), expanded) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        restored, storage_reader=reader, no_dist=True
    )
    for key in state:
        torch.testing.assert_close(restored[key], state[key], rtol=0, atol=0)
    restored[f"net.k_proj_moe_gen.delta_a{suffix}"] = torch.empty(32, 7)
    with pytest.raises(ValueError, match="KV delta shape mismatch"):
        _pop_new_kv_deltas(restored, reader.read_metadata(), {})
    metadata = reader.read_metadata()
    for key in list(metadata.state_dict_metadata):
        if key.endswith((".delta_a.weight", ".delta_b.weight")):
            metadata.state_dict_metadata[key.removesuffix(".weight")] = metadata.state_dict_metadata.pop(key)
    with pytest.raises(ValueError, match="Legacy raw concatenated KV factors"):
        _pop_new_kv_deltas(state, metadata, {})


def _distributed_conversion_worker(rank: int, rendezvous: str, checkpoint: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        suffix = ".weight"
        mesh = init_device_mesh("cpu", (2,))
        # Exercise redistribution and a full GQA gather across both ranks.
        torch.manual_seed(17)
        weight = torch.randn(6, 20)
        source = {"net.k_proj_moe_gen.weight": distribute_tensor(weight, mesh, [Shard(0)])}
        dcp.save(source, storage_writer=FileSystemWriter(checkpoint))  # pyright: ignore[reportPrivateImportUsage]
        state = {
            "net.k_proj_moe_gen.weight": distribute_tensor(torch.empty(12, 20), mesh, [Shard(0)]),
            f"net.k_proj_moe_gen.delta_a{suffix}": distribute_tensor(torch.empty((12, 12)), mesh, [Shard(0)]),
            f"net.k_proj_moe_gen.delta_b{suffix}": distribute_tensor(torch.empty((12, 20)), mesh, [Shard(0)]),
        }
        reader = FileSystemReader(checkpoint)
        expanded = _swap_in_checkpoint_kv_head_shapes(state, reader.read_metadata(), [])
        targets = _pop_new_kv_deltas(state, reader.read_metadata(), expanded)
        dcp.load(state, storage_reader=reader)  # pyright: ignore[reportPrivateImportUsage]
        _initialize_loaded_kv_deltas(state, targets, head_dim=2)
        # Three source heads become six independent target heads.
        model = nn.Module()
        setattr(model, "head_dim", 2)
        model.k_proj_moe_gen = nn.Linear(20, 12, bias=False)
        _expand_loaded_kv_heads(state, expanded, model)
        torch.testing.assert_close(state["net.k_proj_moe_gen.weight"].full_tensor(), repeat_kv_heads(weight, 2, 2))
        b = state[f"net.k_proj_moe_gen.delta_b{suffix}"].full_tensor().reshape(6, 2, 20)
        torch.testing.assert_close(weight @ b.transpose(-1, -2), torch.zeros(6, 6, 2), atol=1e-6, rtol=0)
        assert torch.count_nonzero(state[f"net.k_proj_moe_gen.delta_a{suffix}"].full_tensor()) == 0
    finally:
        dist.destroy_process_group()


def test_distributed_conversion(tmp_path: Path) -> None:
    mp.spawn(  # pyright: ignore[reportPrivateImportUsage]
        _distributed_conversion_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path / "checkpoint")),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("moe", [False, True])
def test_model_config_threads_delta_knobs_and_fresh_initialization(moe: bool) -> None:
    config_type = Qwen3VLMoeMoTConfig if moe else Qwen3VLMoTConfig
    config = config_type(
        {
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 16,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
            }
        },
        gen_num_key_value_heads=4,
        gen_kv_delta_rank=3,
        gen_kv_delta_lambda=2.0,
    )
    model = (
        Qwen3VLMoeTextForCausalLM(config) if isinstance(config, Qwen3VLMoeMoTConfig) else Qwen3VLTextForCausalLM(config)
    )
    model.init_moe()
    attention = model.get_submodule("model.layers.0.self_attn")
    assert isinstance(attention, PackedAttentionMoT)
    for kind in ("k", "v"):
        projection = getattr(attention, f"{kind}_proj_moe_gen")
        original = getattr(attention, f"{kind}_proj").weight
        assert isinstance(projection, ComplementaryKVLinear)
        assert projection.delta_rank == 3 and projection.delta_lambda == 2.0
        torch.testing.assert_close(projection.weight, repeat_kv_heads(original, 8, 2))
        torch.testing.assert_close(
            original @ projection.delta_b_weight.reshape(4, 3, 32).transpose(-1, -2),
            torch.zeros(4, 16, 3),
            atol=1e-6,
            rtol=0,
        )
        assert torch.count_nonzero(projection.delta_a_weight) == 0


def test_dense_cross_head_learning_and_standard_optimizer_routing() -> None:
    layer = ComplementaryKVLinear(24, 16, head_dim=4, rank=3, delta_lambda=1).double()
    assert isinstance(layer.delta_a, nn.Linear) and isinstance(layer.delta_b, nn.Linear)
    with torch.no_grad():
        layer.delta_b_weight.copy_(complementary_basis(torch.randn(8, 24), 4, 3, 42).reshape(12, 24))
    layer(torch.randn(7, 24, dtype=torch.float64)).square().sum().backward()
    assert layer.delta_a_weight.grad is not None
    # First head learns coefficients for another head's B block immediately.
    assert torch.count_nonzero(layer.delta_a_weight.grad[:4, 3:6]) > 0
    ids = {id(p) for p in layer.parameters()}
    ortho, aux, _ = split_orthogonalizable_params(layer, ids)
    assert {id(p) for p in ortho} == ids
    assert not aux
    ortho, aux, _ = split_orthogonalizable_params(
        layer, ids, orthogonalize_skip_patterns=(r"(?:^|\.)delta_b\.weight$",)
    )
    assert {id(p) for p in aux} == {id(layer.delta_b_weight)}


@pytest.mark.parametrize("compiled", [False, True])
def test_checkpoint_wrapped_factor_routing_and_gradients(compiled: bool) -> None:
    layer = ComplementaryKVLinear(24, 16, head_dim=4, rank=3, delta_lambda=1)
    with torch.no_grad():
        layer.delta_b_weight.normal_()
    block = nn.Sequential(OrderedDict(k_proj_moe_gen=layer))
    x = torch.randn(5, 24, requires_grad=True)
    expected = block(x).detach()
    wrapped = apply_ac_to_module(block, ActivationCheckpointingConfig(mode="full"))
    if compiled:
        wrapped = torch.compile(wrapped, backend="eager", fullgraph=True)
    assert isinstance(wrapped, nn.Module)
    model = nn.ModuleList([wrapped])
    ortho, aux, names = split_orthogonalizable_params(model, {id(p) for p in model.parameters()})
    factors = {id(layer.delta_a_weight), id(layer.delta_b_weight)}
    assert factors <= {id(p) for p in ortho}
    assert factors.isdisjoint({id(p) for p in aux})
    factor_names = [name for p, name in names.items() if id(p) in factors]
    assert all("_checkpoint_wrapped_module" in name for name in factor_names)
    if compiled:
        assert all("_orig_mod" in name for name in factor_names)
    out = wrapped(x)
    torch.testing.assert_close(out.detach(), expected)
    out.square().sum().backward()
    assert layer.delta_a_weight.grad is not None and torch.count_nonzero(layer.delta_a_weight.grad) > 0
    assert layer.delta_b_weight.grad is not None and torch.count_nonzero(layer.delta_b_weight.grad) == 0
    with torch.no_grad():
        layer.delta_a_weight.add_(layer.delta_a_weight.grad, alpha=-0.001)
    model.zero_grad(set_to_none=True)
    wrapped(x).square().sum().backward()
    assert layer.delta_b_weight.grad is not None and torch.count_nonzero(layer.delta_b_weight.grad) > 0


def test_existing_raw_and_stacked_expert_routing_is_unchanged() -> None:
    model = nn.Module()
    model.register_parameter("raw_matrix", nn.Parameter(torch.randn(8, 8)))
    model.register_parameter("down_proj", nn.Parameter(torch.randn(2, 8, 8)))
    ortho, aux, names = split_orthogonalizable_params(
        model,
        {id(p) for p in model.parameters()},
        expert_param_keywords=("down_proj",),
        orthogonalize_skip_patterns=(r".*",),
    )
    # Existing skip patterns apply to Linear weights, not raw stacked experts.
    assert {names[p] for p in ortho} == {"down_proj"}
    assert {names[p] for p in aux} == {"raw_matrix"}


@pytest.mark.parametrize("base_init", ["preserve", "pool_replicate"])
def test_mha_source_initialization_and_resume(tmp_path: Path, base_init: str) -> None:
    source = {
        f"{tree}.{kind}_proj_moe_gen.weight": torch.randn(16, 24, dtype=torch.float64)
        for tree in ("net", "net_ema")
        for kind in ("k", "v")
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path / "mha")), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path / "mha"))
    state = {}
    for name, weight in source.items():
        prefix = name.removesuffix("weight")
        state[name] = torch.empty_like(weight)
        state[prefix + "delta_a.weight"] = torch.empty(16, 12, dtype=weight.dtype)
        state[prefix + "delta_b.weight"] = torch.empty(12, 24, dtype=weight.dtype)
    options = dict(delta_init="orthogonal_residual", source_attention="mha", base_init=base_init, pooled_num_kv_heads=2)
    expanded = _swap_in_checkpoint_kv_head_shapes(state, reader.read_metadata(), [])
    assert not expanded
    targets = _pop_new_kv_deltas(
        state,
        reader.read_metadata(),
        expanded,
        options,
        head_dim=4,
        keys_to_skip_loading=["delta_a.weight", "delta_b.weight"],
    )
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        state, storage_reader=reader, no_dist=True
    )
    _initialize_loaded_kv_deltas(state, targets, head_dim=4, init_options=options)
    for name, weight in source.items():
        prefix = name.removesuffix("weight")
        pooled = weight.reshape(2, 2, 4, 24).mean(1).reshape(8, 24)
        expected = weight if base_init == "preserve" else repeat_kv_heads(pooled, 4, 2)
        torch.testing.assert_close(state[name], expected, rtol=0, atol=0)
        a, b = state[prefix + "delta_a.weight"], state[prefix + "delta_b.weight"]
        assert a.count_nonzero() == 0
        blocks = b.reshape(4, 3, 24)
        torch.testing.assert_close(pooled @ b.T, torch.zeros(8, 12, dtype=weight.dtype), atol=1e-12, rtol=0)
        torch.testing.assert_close(
            blocks @ blocks.transpose(-1, -2), torch.eye(3, dtype=weight.dtype).expand(4, -1, -1)
        )
        assert not torch.equal(blocks[0], blocks[1])
        x = torch.randn(5, 24, dtype=weight.dtype)
        torch.testing.assert_close(
            torch.nn.functional.linear(x, state[name] + a @ b), torch.nn.functional.linear(x, expected)
        )
        # Both base choices must produce exactly the same B for the same source/name.
        other_state = {name: weight.clone()}
        _initialize_loaded_kv_deltas(
            other_state,
            {prefix + "delta_a.weight": a, prefix + "delta_b.weight": b},
            4,
            dict(options, base_init="pool_replicate" if base_init == "preserve" else "preserve"),
        )
        torch.testing.assert_close(other_state[prefix + "delta_b.weight"], b, rtol=0, atol=0)
        a.normal_()  # Saved learned factors must never be reset by a subsequent load.
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        state, storage_writer=FileSystemWriter(str(tmp_path / "resume")), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path / "resume"))
    restored = {k: torch.zeros_like(v) for k, v in state.items()}
    assert _pop_new_kv_deltas(restored, reader.read_metadata(), {}, options, 4) == {}
    assert _pop_new_kv_deltas(restored, reader.read_metadata(), {}) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        restored, storage_reader=reader, no_dist=True
    )
    for key in state:
        torch.testing.assert_close(restored[key], state[key], rtol=0, atol=0)


@pytest.mark.parametrize("tree", ["net", "net_ema"])
@pytest.mark.parametrize("kind", ["k", "v"])
@pytest.mark.parametrize("missing", [("a", "b"), ("a",), ("b",)])
@pytest.mark.parametrize("explicit_policy", [False, True])
def test_saved_kv_factors_require_matching_target(
    tmp_path: Path, tree: str, kind: str, missing: tuple[str, ...], explicit_policy: bool
) -> None:
    prefix = f"{tree}.{kind}_proj_moe_gen."
    source = {
        prefix + "weight": torch.randn(16, 24),
        prefix + "delta_a.weight": torch.randn(16, 12),
        prefix + "delta_b.weight": torch.randn(12, 24),
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    excluded = {prefix + f"delta_{factor}.weight" for factor in missing}
    state = {key: torch.zeros_like(value) for key, value in source.items() if key not in excluded}
    original_keys = set(state)
    # None is used by ordinary resume and by warm starts without kv_init.
    options = dict(source_attention="mha", base_init="preserve", delta_init=None) if explicit_policy else None
    with pytest.raises(ValueError, match="Checkpoint KV factors have no matching target parameters"):
        _pop_new_kv_deltas(state, reader.read_metadata(), {}, options)
    assert set(state) == original_keys
    assert all(value.count_nonzero() == 0 for value in state.values())

    # The matching graph must restore the learned factors without reinitializing.
    restored = {key: torch.zeros_like(value) for key, value in source.items()}
    assert _pop_new_kv_deltas(restored, reader.read_metadata(), {}) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        restored, storage_reader=reader, no_dist=True
    )
    for key in source:
        torch.testing.assert_close(restored[key], source[key], rtol=0, atol=0)


@pytest.mark.parametrize("tree", ["net", "net_ema"])
@pytest.mark.parametrize("kind", ["k", "v"])
@pytest.mark.parametrize("skip", ["delta_a.weight", "delta_b.weight", "delta_"])
def test_saved_kv_factors_cannot_be_skipped(tmp_path: Path, tree: str, kind: str, skip: str) -> None:
    prefix = f"{tree}.{kind}_proj_moe_gen."
    source = {
        prefix + "weight": torch.randn(16, 24),
        prefix + "delta_a.weight": torch.randn(16, 12),
        prefix + "delta_b.weight": torch.randn(12, 24),
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    state = {key: torch.zeros_like(value) for key, value in source.items()}
    # This guard must work even without an explicit kv_init policy.
    with pytest.raises(ValueError, match="keys_to_skip_loading excludes them"):
        _pop_new_kv_deltas(state, reader.read_metadata(), {}, keys_to_skip_loading=[skip])
    assert state.keys() == source.keys()
    assert all(value.count_nonzero() == 0 for value in state.values())
    # Same-job resume clears skips; optimizer-only and unrelated skips must not
    # prevent the model's saved factors from loading unchanged.
    for skips in ([], ["delta_a.weight.", "delta_b.weight."], ["unrelated"]):
        assert _pop_new_kv_deltas(state, reader.read_metadata(), {}, keys_to_skip_loading=skips) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        state, storage_reader=reader, no_dist=True
    )
    for key in source:
        torch.testing.assert_close(state[key], source[key], rtol=0, atol=0)


@pytest.mark.parametrize("source_heads,base_init", [(2, "replicate"), (4, "preserve"), (4, "pool_replicate")])
@pytest.mark.parametrize("same_weights", [True, False])
@pytest.mark.parametrize("kind", ["k", "v"])
def test_kv_initialization_aligns_net_ema_seeds(
    source_heads: int, base_init: str, same_weights: bool, kind: str
) -> None:
    name = f"language_model.model.layers.3.self_attn.{kind}_proj_moe_gen."
    weight = torch.randn(source_heads * 4, 24, dtype=torch.float64)
    ema_weight = weight.clone() if same_weights else torch.randn_like(weight)
    state = {"net." + name + "weight": weight.clone(), "net_ema." + name + "weight": ema_weight.clone()}
    targets = {
        tree + name + factor: torch.empty(shape, dtype=weight.dtype)
        for tree in ("net.", "net_ema.")
        for factor, shape in (("delta_a.weight", (16, 12)), ("delta_b.weight", (12, 24)))
    }
    _initialize_loaded_kv_deltas(
        state, targets, head_dim=4, init_options=dict(base_init=base_init, pooled_num_kv_heads=2)
    )
    for tree, loaded in (("net.", weight), ("net_ema.", ema_weight)):
        source = loaded if source_heads == 2 else loaded.reshape(2, 2, 4, 24).mean(1).reshape(8, 24)
        b = state[tree + name + "delta_b.weight"]
        # Both copies draw the same samples, but use their own source row spaces.
        expected = complementary_basis(source, heads=4, rank=3, seed=delta_seed(name)).reshape(12, 24)
        torch.testing.assert_close(b, expected, rtol=0, atol=0)
        torch.testing.assert_close(source @ b.T, torch.zeros(8, 12, dtype=weight.dtype), atol=1e-12, rtol=0)
        blocks = b.reshape(4, 3, 24)
        torch.testing.assert_close(blocks @ blocks.mT, torch.eye(3, dtype=weight.dtype).expand(4, 3, 3))
        assert state[tree + name + "delta_a.weight"].count_nonzero() == 0
    if same_weights:
        torch.testing.assert_close(
            state["net." + name + "delta_b.weight"], state["net_ema." + name + "delta_b.weight"], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "options",
    [
        None,
        dict(delta_init="orthogonal_residual", source_attention="gqa", base_init="preserve", pooled_num_kv_heads=2),
        dict(delta_init="orthogonal_residual", source_attention="mha", base_init="replicate", pooled_num_kv_heads=2),
        dict(delta_init="orthogonal_residual", source_attention="mha", base_init="preserve"),
        dict(delta_init="orthogonal_residual", source_attention="mha", base_init="preserve", pooled_num_kv_heads=3),
    ],
)
def test_mha_source_requires_valid_explicit_policy(tmp_path: Path, options: dict[str, object] | None) -> None:
    name = "net.k_proj_moe_gen."
    source = {name + "weight": torch.randn(16, 24)}
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    metadata = FileSystemReader(str(tmp_path)).read_metadata()
    state = {**source, name + "delta_a.weight": torch.empty(16, 12), name + "delta_b.weight": torch.empty(12, 24)}
    with pytest.raises(ValueError):
        _pop_new_kv_deltas(state, metadata, {}, options, 4)
    assert len(state) == 3  # Validation must fail before mutation.


def test_gqa_source_explicit_policy_matches_default(tmp_path: Path) -> None:
    prefix = "net.k_proj_moe_gen."
    source = {prefix + "weight": torch.randn(8, 24)}
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    metadata = FileSystemReader(str(tmp_path)).read_metadata()
    template = {
        prefix + "weight": torch.empty(16, 24),
        prefix + "delta_a.weight": torch.empty(16, 12),
        prefix + "delta_b.weight": torch.empty(12, 24),
    }
    results = []
    for options in [
        None,
        dict(delta_init="orthogonal_residual", source_attention="gqa", base_init="replicate", pooled_num_kv_heads=None),
    ]:
        state = {k: v.clone() for k, v in template.items()}
        expanded = _swap_in_checkpoint_kv_head_shapes(state, metadata, [])
        targets = _pop_new_kv_deltas(state, metadata, expanded, options, 4)
        state[prefix + "weight"] = source[prefix + "weight"].clone()
        _initialize_loaded_kv_deltas(state, targets, 4, options)
        results.append(state)
    for key in results[0]:
        torch.testing.assert_close(results[0][key], results[1][key], rtol=0, atol=0)
    state = {k: v.clone() for k, v in template.items()}
    expanded = _swap_in_checkpoint_kv_head_shapes(state, metadata, [])
    with pytest.raises(ValueError, match="source_attention"):
        _pop_new_kv_deltas(state, metadata, expanded, dict(delta_init="orthogonal_residual", source_attention="mha"), 4)


def _distributed_mha_conversion_worker(rank: int, rendezvous: str, checkpoint: str, base_init: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(17)
        weight = torch.randn(12, 20)
        prefix = "net.k_proj_moe_gen."
        source = {prefix + "weight": distribute_tensor(weight, mesh, [Shard(0)])}
        dcp.save(source, storage_writer=FileSystemWriter(checkpoint))  # pyright: ignore[reportPrivateImportUsage]
        state = {
            prefix + "weight": distribute_tensor(torch.empty(12, 20), mesh, [Shard(0)]),
            prefix + "delta_a.weight": distribute_tensor(torch.empty(12, 12), mesh, [Shard(0)]),
            prefix + "delta_b.weight": distribute_tensor(torch.empty(12, 20), mesh, [Shard(0)]),
        }
        options = dict(
            delta_init="orthogonal_residual", source_attention="mha", base_init=base_init, pooled_num_kv_heads=3
        )
        reader = FileSystemReader(checkpoint)
        targets = _pop_new_kv_deltas(state, reader.read_metadata(), {}, options, 2)
        dcp.load(state, storage_reader=reader)  # pyright: ignore[reportPrivateImportUsage]
        _initialize_loaded_kv_deltas(state, targets, 2, options)
        pooled = weight.double().reshape(3, 2, 2, 20).mean(1).reshape(6, 20)
        expected = weight if base_init == "preserve" else repeat_kv_heads(pooled, 2, 2).float()
        torch.testing.assert_close(state[prefix + "weight"].full_tensor(), expected, rtol=0, atol=0)
        assert torch.count_nonzero(state[prefix + "delta_a.weight"].full_tensor()) == 0
        b = state[prefix + "delta_b.weight"].full_tensor().double()
        torch.testing.assert_close(pooled @ b.T, torch.zeros(6, 12, dtype=torch.float64), atol=1e-6, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("base_init", ["preserve", "pool_replicate"])
def test_distributed_mha_conversion(tmp_path: Path, base_init: str) -> None:
    mp.spawn(  # pyright: ignore[reportPrivateImportUsage]
        _distributed_mha_conversion_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path / "checkpoint"), base_init),
        nprocs=2,
        join=True,
    )


def _distributed_bf16_mha_conversion_worker(rank: int, rendezvous: str, checkpoint: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(23)
        weight = torch.randn(12, 20, dtype=torch.float32)
        bias = torch.randn(12, dtype=torch.float32)
        prefix = "net.k_proj_moe_gen."
        source = {
            prefix + "weight": distribute_tensor(weight, mesh, [Shard(0)]),
            prefix + "bias": distribute_tensor(bias, mesh, [Shard(0)]),
        }
        dcp.save(source, storage_writer=FileSystemWriter(checkpoint))  # pyright: ignore[reportPrivateImportUsage]
        state = {
            prefix + "weight": distribute_tensor(torch.empty(12, 20, dtype=torch.bfloat16), mesh, [Shard(0)]),
            prefix + "bias": distribute_tensor(torch.empty(12, dtype=torch.bfloat16), mesh, [Shard(0)]),
            prefix + "delta_a.weight": distribute_tensor(torch.empty(12, 12, dtype=torch.bfloat16), mesh, [Shard(0)]),
            prefix + "delta_b.weight": distribute_tensor(torch.empty(12, 20, dtype=torch.bfloat16), mesh, [Shard(0)]),
        }
        options = dict(
            delta_init="orthogonal_residual", source_attention="mha", base_init="pool_replicate", pooled_num_kv_heads=3
        )
        reader = FileSystemReader(checkpoint)
        metadata = reader.read_metadata()
        targets = _pop_new_kv_deltas(state, metadata, {}, options, 2)
        with _checkpoint_precision_kv_conversion(state, targets, metadata, options):
            dcp.load(state, storage_reader=reader)  # pyright: ignore[reportPrivateImportUsage]
            _initialize_loaded_kv_deltas(state, targets, 2, options)
        for key, value in state.items():
            assert value.dtype == torch.bfloat16, key
            assert value.placements == (Shard(0),), key
        pooled_w = weight.double().reshape(3, 2, 2, 20).mean(1).reshape(6, 20)
        expected_w = repeat_kv_heads(pooled_w, 2, 2).float().to(torch.bfloat16)
        assert torch.equal(state[prefix + "weight"].full_tensor(), expected_w)
        pooled_b = bias.double().reshape(3, 2, 2).mean(1).flatten()
        expected_b = repeat_kv_heads(pooled_b, 2, 2).float().to(torch.bfloat16)
        assert torch.equal(state[prefix + "bias"].full_tensor(), expected_b)
        expected_delta_b = (
            complementary_basis(pooled_w, heads=6, rank=2, seed=delta_seed("k_proj_moe_gen."))
            .reshape(12, 20)
            .float()
            .to(torch.bfloat16)
        )
        assert torch.equal(state[prefix + "delta_b.weight"].full_tensor(), expected_delta_b)
        assert torch.count_nonzero(state[prefix + "delta_a.weight"].full_tensor()) == 0
    finally:
        dist.destroy_process_group()


def test_distributed_bf16_mha_conversion_uses_checkpoint_precision(tmp_path: Path) -> None:
    mp.spawn(  # pyright: ignore[reportPrivateImportUsage]
        _distributed_bf16_mha_conversion_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path / "checkpoint")),
        nprocs=2,
        join=True,
    )


def test_partial_mha_factors_are_rejected(tmp_path: Path) -> None:
    prefix = "net.k_proj_moe_gen."
    source = {prefix + "weight": torch.randn(16, 24), prefix + "delta_a.weight": torch.randn(16, 12)}
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    metadata = FileSystemReader(str(tmp_path)).read_metadata()
    state = {**source, prefix + "delta_b.weight": torch.empty(12, 24)}
    with pytest.raises(ValueError, match="Partial checkpoint"):
        _pop_new_kv_deltas(
            state,
            metadata,
            {},
            dict(delta_init="orthogonal_residual", source_attention="mha", base_init="preserve", pooled_num_kv_heads=2),
            4,
        )


@pytest.mark.parametrize("base_init", ["preserve", "pool_replicate"])
def test_mha_source_bias_follows_base_choice(base_init: str) -> None:
    prefix = "net.k_proj_moe_gen."
    weight, bias = torch.randn(16, 24), torch.randn(16)
    state = {prefix + "weight": weight.clone(), prefix + "bias": bias.clone()}
    targets = {prefix + "delta_a.weight": torch.empty(16, 12), prefix + "delta_b.weight": torch.empty(12, 24)}
    _initialize_loaded_kv_deltas(state, targets, 4, dict(base_init=base_init, pooled_num_kv_heads=2))
    expected = (
        bias
        if base_init == "preserve"
        else repeat_kv_heads(bias.double().reshape(2, 2, 4).mean(1).flatten(), 4, 2).float()
    )
    torch.testing.assert_close(state[prefix + "bias"], expected, rtol=0, atol=0)


def test_mha_pool_replicate_preserves_skipped_bias(tmp_path: Path) -> None:
    """Explicitly skipped K/V bias must keep its initial value under ``base_init='pool_replicate'``."""
    source = {
        "net.k_proj_moe_gen.weight": torch.randn(16, 24),
        "net.k_proj_moe_gen.bias": torch.full((16,), 100.0),
        "net.v_proj_moe_gen.weight": torch.randn(16, 24),
        "net.v_proj_moe_gen.bias": torch.randn(16),
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    metadata = reader.read_metadata()

    initial_k_bias = torch.arange(16, dtype=torch.float32)
    state = {
        "net.k_proj_moe_gen.weight": torch.empty(16, 24),
        "net.k_proj_moe_gen.bias": initial_k_bias.clone(),
        "net.k_proj_moe_gen.delta_a.weight": torch.empty(16, 12),
        "net.k_proj_moe_gen.delta_b.weight": torch.empty(12, 24),
        "net.v_proj_moe_gen.weight": torch.empty(16, 24),
        "net.v_proj_moe_gen.bias": torch.full((16,), -99.0),
        "net.v_proj_moe_gen.delta_a.weight": torch.empty(16, 12),
        "net.v_proj_moe_gen.delta_b.weight": torch.empty(12, 24),
    }
    options = dict(
        source_attention="mha",
        base_init="pool_replicate",
        delta_init="orthogonal_residual",
        pooled_num_kv_heads=2,
    )
    skips = ["k_proj_moe_gen.bias"]
    targets = _pop_new_kv_deltas(state, metadata, {}, options, head_dim=4, keys_to_skip_loading=skips)
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        state,
        storage_reader=reader,
        planner=CustomLoadPlanner(keys_to_skip_loading=skips),
        no_dist=True,
    )
    _initialize_loaded_kv_deltas(state, targets, head_dim=4, init_options=options, keys_to_skip_loading=skips)

    # Skipped k_proj bias keeps its exact initial values without pooling/replication.
    torch.testing.assert_close(state["net.k_proj_moe_gen.bias"], initial_k_bias, rtol=0, atol=0)
    # Unskipped v_proj bias is still loaded from the checkpoint and pooled/replicated.
    expected_v_bias = repeat_kv_heads(
        source["net.v_proj_moe_gen.bias"].double().reshape(2, 2, 4).mean(1).flatten(), 4, 2
    ).float()
    torch.testing.assert_close(state["net.v_proj_moe_gen.bias"], expected_v_bias, rtol=0, atol=0)
    # Both weights are pooled/replicated as usual.
    for kind in ("k", "v"):
        key = f"net.{kind}_proj_moe_gen.weight"
        expected_w = repeat_kv_heads(source[key].double().reshape(2, 2, 4, 24).mean(1).reshape(8, 24), 4, 2).float()
        torch.testing.assert_close(state[key], expected_w, rtol=0, atol=0)


@pytest.mark.parametrize(
    "source_heads,target_heads,base_init,residual,pool",
    [
        (2, 2, "preserve", False, None),
        (2, 4, "replicate", False, None),
        (2, 4, "replicate", True, None),
        (4, 4, "pool_replicate", True, 2),
        (4, 4, "preserve", True, 2),
        (4, 4, "preserve", False, None),
    ],
)
def test_explicit_kv_initialization_scenarios(
    tmp_path: Path, source_heads: int, target_heads: int, base_init: str, residual: bool, pool: int | None
) -> None:
    source = {"net.k_proj_moe_gen.weight": torch.randn(source_heads * 4, 24)}
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    model = nn.Module()
    setattr(model, "head_dim", 4)
    setattr(model, "num_attention_heads", 4)
    model.k_proj_moe_gen = nn.Linear(24, target_heads * 4, bias=False)
    state = {"net.k_proj_moe_gen.weight": torch.empty(target_heads * 4, 24)}
    if residual:
        state.update(
            {
                "net.k_proj_moe_gen.delta_a.weight": torch.empty(16, 12),
                "net.k_proj_moe_gen.delta_b.weight": torch.empty(12, 24),
            }
        )
    options = dict(
        source_attention="gqa" if source_heads < 4 else "mha",
        base_init=base_init,
        delta_init="orthogonal_residual" if residual else None,
        pooled_num_kv_heads=pool,
    )
    _validate_kv_init(state, reader.read_metadata(), options, model, [])
    expanded = _swap_in_checkpoint_kv_head_shapes(state, reader.read_metadata(), [])
    targets = _pop_new_kv_deltas(state, reader.read_metadata(), expanded, options, 4)
    assert bool(targets) == residual
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        state, storage_reader=reader, no_dist=True
    )
    _initialize_loaded_kv_deltas(state, targets, 4, options)
    _expand_loaded_kv_heads(state, expanded, model)
    loaded = source["net.k_proj_moe_gen.weight"]
    if base_init == "preserve":
        expected = loaded
    elif base_init == "replicate":
        expected = repeat_kv_heads(loaded, 4, 2)
    else:
        expected = repeat_kv_heads(loaded.double().reshape(2, 2, 4, 24).mean(1).reshape(8, 24), 4, 2).float()
    torch.testing.assert_close(state["net.k_proj_moe_gen.weight"], expected, rtol=0, atol=0)
    if residual:
        # A saved delta checkpoint restores unchanged even with its original GQA
        # conversion policy still present in the experiment config.
        saved_path = str(tmp_path / "saved_delta")
        state["net.k_proj_moe_gen.delta_a.weight"].normal_()
        dcp.save(  # pyright: ignore[reportPrivateImportUsage]
            state, storage_writer=FileSystemWriter(saved_path), no_dist=True
        )
        saved_metadata = FileSystemReader(saved_path).read_metadata()
        _validate_kv_init(state, saved_metadata, options, model, [])
        assert _pop_new_kv_deltas(state, saved_metadata, {}, options, 4) == {}
    # Same-job resume passes None, ignoring even an original source-type assertion.
    _validate_kv_init(state, reader.read_metadata(), None, model, [])
    # Source identification must be enforced even for the two no-factor GQA cases.
    bad = dict(options, source_attention="mha" if source_heads < 4 else "gqa")
    template = {"net.k_proj_moe_gen.weight": torch.empty(target_heads * 4, 24)}
    if residual:
        template.update({key: value for key, value in state.items() if ".delta_" in key})
    with pytest.raises(ValueError, match="source_attention"):
        _validate_kv_init(template, reader.read_metadata(), bad, model, [])
    with pytest.raises(ValueError, match="delta_init"):
        _validate_kv_init(
            template,
            reader.read_metadata(),
            dict(options, delta_init=None if residual else "orthogonal_residual"),
            model,
            [],
        )
    with pytest.raises(ValueError, match="delta_init"):
        _validate_kv_init(template, reader.read_metadata(), dict(options, delta_init="none"), model, [])


@pytest.mark.parametrize("ema", [False, True])
def test_inference_planner_validates_selected_kv_factors(tmp_path: Path, ema: bool) -> None:
    prefix = "k_proj_moe_gen."
    source = {
        tree + prefix + name: torch.full(shape, value)
        for tree, value in (("net.", 2.0), ("net_ema.", 3.0))
        for name, shape in (("weight", (4, 6)), ("delta_a.weight", (4, 2)), ("delta_b.weight", (2, 6)))
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    plain = {"net." + prefix + "weight": torch.zeros(4, 6)}
    planner = CustomLoadPlanner(load_ema_to_reg=ema)
    planner.set_up_planner(plain, reader.read_metadata())
    with pytest.raises(ValueError, match="Checkpoint KV factors have no matching target parameters"):
        planner.create_local_plan()
    target = {key: torch.zeros_like(value) for key, value in source.items() if key.startswith("net.")}
    skipped = CustomLoadPlanner(load_ema_to_reg=ema, keys_to_skip_loading=["delta_a.weight"])
    skipped.set_up_planner(target, reader.read_metadata())
    with pytest.raises(ValueError, match="Checkpoint KV factors have no matching target parameters"):
        skipped.create_local_plan()
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        target, storage_reader=reader, planner=CustomLoadPlanner(load_ema_to_reg=ema), no_dist=True
    )
    for key, value in target.items():
        source_key = key.replace("net.", "net_ema.") if ema else key
        torch.testing.assert_close(value, source[source_key])


@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize(("saved_kind", "missing_kind"), [("a", "b"), ("b", "a")])
def test_inference_planner_rejects_partial_kv_factor_pair_before_skips(
    tmp_path: Path, ema: bool, saved_kind: str, missing_kind: str
) -> None:
    """Half-saved A/B pairs must fail even when the missing factor is skipped or allow_partial_load=True."""
    prefix = "k_proj_moe_gen."
    shapes = {"a": (4, 2), "b": (2, 6)}
    source = {
        tree + prefix + name: torch.full(shape, value)
        for tree, value in (("net.", 2.0), ("net_ema.", 3.0))
        for name, shape in (("weight", (4, 6)), (f"delta_{saved_kind}.weight", shapes[saved_kind]))
    }
    partial_dir = tmp_path / f"partial_{saved_kind}"
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(partial_dir)), no_dist=True
    )
    reader = FileSystemReader(str(partial_dir))
    target = {
        "net." + prefix + "weight": torch.zeros(4, 6),
        "net." + prefix + "delta_a.weight": torch.ones(4, 2),
        "net." + prefix + "delta_b.weight": torch.ones(2, 6),
    }
    with pytest.raises((ValueError, CheckpointException), match="Partial checkpoint KV factors"):
        dcp.load(  # pyright: ignore[reportPrivateImportUsage]
            target,
            storage_reader=reader,
            planner=CustomLoadPlanner(
                load_ema_to_reg=ema,
                keys_to_skip_loading=[f"delta_{missing_kind}.weight"],
            ),
            no_dist=True,
        )
    with pytest.raises((ValueError, CheckpointException), match="Partial checkpoint KV factors"):
        dcp.load(  # pyright: ignore[reportPrivateImportUsage]
            target,
            storage_reader=reader,
            planner=CustomLoadPlanner(load_ema_to_reg=ema, allow_partial_load=True),
            no_dist=True,
        )

    # Legitimate factor-free checkpoints (neither A nor B saved) still load when both factors are skipped.
    factor_free_dir = tmp_path / "factor_free"
    factor_free_source = {
        tree + prefix + "weight": torch.full((4, 6), value) for tree, value in (("net.", 2.0), ("net_ema.", 3.0))
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        factor_free_source, storage_writer=FileSystemWriter(str(factor_free_dir)), no_dist=True
    )
    factor_free_target = {
        "net." + prefix + "weight": torch.zeros(4, 6),
        "net." + prefix + "delta_a.weight": torch.zeros(4, 2),
        "net." + prefix + "delta_b.weight": torch.zeros(2, 6),
    }
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        factor_free_target,
        storage_reader=FileSystemReader(str(factor_free_dir)),
        planner=CustomLoadPlanner(
            load_ema_to_reg=ema,
            keys_to_skip_loading=["delta_a.weight", "delta_b.weight"],
        ),
        no_dist=True,
    )
    expected_weight = factor_free_source[("net_ema." if ema else "net.") + prefix + "weight"]
    torch.testing.assert_close(factor_free_target["net." + prefix + "weight"], expected_weight)


def test_unused_ema_factors_do_not_block_regular_load(tmp_path: Path) -> None:
    source = {
        "net.k_proj_moe_gen.weight": torch.ones(4, 6),
        "net_ema.k_proj_moe_gen.weight": torch.ones(4, 6),
        "net_ema.k_proj_moe_gen.delta_a.weight": torch.ones(4, 2),
        "net_ema.k_proj_moe_gen.delta_b.weight": torch.ones(2, 6),
    }
    full_dir = tmp_path / "full_ema"
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(full_dir)), no_dist=True
    )
    reader = FileSystemReader(str(full_dir))
    target = {"net.k_proj_moe_gen.weight": torch.zeros(4, 6)}
    assert _pop_new_kv_deltas(target, reader.read_metadata(), {}) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        target, storage_reader=reader, planner=CustomLoadPlanner(), no_dist=True
    )
    torch.testing.assert_close(target["net.k_proj_moe_gen.weight"], source["net.k_proj_moe_gen.weight"])

    # A partial factor pair on an unselected EMA branch must also not block loading only net.*.
    partial_ema_dir = tmp_path / "partial_ema"
    partial_ema_source = {key: value for key, value in source.items() if not key.endswith("delta_b.weight")}
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        partial_ema_source, storage_writer=FileSystemWriter(str(partial_ema_dir)), no_dist=True
    )
    partial_target = {"net.k_proj_moe_gen.weight": torch.zeros(4, 6)}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        partial_target,
        storage_reader=FileSystemReader(str(partial_ema_dir)),
        planner=CustomLoadPlanner(),
        no_dist=True,
    )
    torch.testing.assert_close(partial_target["net.k_proj_moe_gen.weight"], source["net.k_proj_moe_gen.weight"])


@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("factored_target", [False, True])
def test_legacy_raw_kv_factors_are_rejected_for_plain_and_factored_targets(
    tmp_path: Path, ema: bool, factored_target: bool
) -> None:
    """Legacy raw ``.delta_a`` / ``.delta_b`` keys must fail validation before load for any target graph."""
    prefix = "k_proj_moe_gen."
    source = {
        tree + prefix + name: torch.full(shape, value)
        for tree, value in (("net.", 0.0), ("net_ema.", 0.0))
        for name, shape in (("weight", (4, 6)),)
    }
    for tree in ("net.", "net_ema."):
        source[tree + prefix + "delta_a"] = torch.ones(4, 2)
        source[tree + prefix + "delta_b"] = torch.ones(2, 6)
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    metadata = reader.read_metadata()

    target: dict[str, torch.Tensor] = {"net." + prefix + "weight": torch.full((4, 6), -1.0)}
    if factored_target:
        target["net." + prefix + "delta_a.weight"] = torch.zeros(4, 2)
        target["net." + prefix + "delta_b.weight"] = torch.zeros(2, 6)

    # Training helper path (_pop_new_kv_deltas) must reject legacy raw keys for both plain and factored targets.
    pop_target = {key.replace("net.", "net_ema.", 1): val for key, val in target.items()} if ema else dict(target)
    with pytest.raises(ValueError, match="Legacy raw concatenated KV factors require checkpoint conversion"):
        _pop_new_kv_deltas(pop_target, metadata, {})

    # Inference / CustomLoadPlanner path (including allow_partial_load or factor skips) must also reject them.
    skips = ["delta_a.weight", "delta_b.weight"] if factored_target else []
    planner = CustomLoadPlanner(load_ema_to_reg=ema, allow_partial_load=True, keys_to_skip_loading=skips)
    planner.set_up_planner(target, metadata)
    with pytest.raises(ValueError, match="Legacy raw concatenated KV factors require checkpoint conversion"):
        planner.create_local_plan()


def test_unused_ema_legacy_factors_do_not_block_regular_load(tmp_path: Path) -> None:
    """Legacy raw factors present only on ``net_ema.*`` reject EMA loads without blocking regular ``net.*`` loads."""
    source = {
        "net.k_proj_moe_gen.weight": torch.full((4, 6), 2.0),
        "net_ema.k_proj_moe_gen.weight": torch.zeros(4, 6),
        "net_ema.k_proj_moe_gen.delta_a": torch.ones(4, 2),
        "net_ema.k_proj_moe_gen.delta_b": torch.ones(2, 6),
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    target = {"net.k_proj_moe_gen.weight": torch.zeros(4, 6)}
    assert _pop_new_kv_deltas(target, reader.read_metadata(), {}) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        target, storage_reader=reader, planner=CustomLoadPlanner(load_ema_to_reg=False), no_dist=True
    )
    torch.testing.assert_close(target["net.k_proj_moe_gen.weight"], source["net.k_proj_moe_gen.weight"])

    ema_planner = CustomLoadPlanner(load_ema_to_reg=True)
    ema_planner.set_up_planner({"net.k_proj_moe_gen.weight": torch.zeros(4, 6)}, reader.read_metadata())
    with pytest.raises(ValueError, match="Legacy raw concatenated KV factors require checkpoint conversion"):
        ema_planner.create_local_plan()


def test_unrelated_delta_a_delta_b_parameters_do_not_trigger_legacy_kv_factor_error(tmp_path: Path) -> None:
    """Unrelated modules using ``.delta_a`` / ``.delta_b`` (raw or Linear) must not trigger KV factor guards."""
    source = {
        "net.unrelated_adapter.delta_a": torch.full((4, 2), 3.0),
        "net.unrelated_adapter.delta_b": torch.full((2, 6), 4.0),
        "net.custom_k_proj_moe_gen.delta_a": torch.full((4, 2), 5.0),
        "net.adapter.delta_a.weight": torch.full((4, 2), 6.0),
        "net.custom_k_proj_moe_gen.delta_a.weight": torch.full((4, 2), 7.0),
        "net.k_proj_moe_gen.sub.delta_a.weight": torch.full((4, 2), 8.0),
        "net.k_proj_moe_gen.weight": torch.full((4, 6), 2.0),
    }
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        source, storage_writer=FileSystemWriter(str(tmp_path)), no_dist=True
    )
    reader = FileSystemReader(str(tmp_path))
    metadata = reader.read_metadata()

    target = {
        "net.unrelated_adapter.delta_a": torch.zeros(4, 2),
        "net.unrelated_adapter.delta_b": torch.zeros(2, 6),
        "net.custom_k_proj_moe_gen.delta_a": torch.zeros(4, 2),
        "net.adapter.delta_a.weight": torch.zeros(4, 2),
        "net.custom_k_proj_moe_gen.delta_a.weight": torch.zeros(4, 2),
        "net.k_proj_moe_gen.sub.delta_a.weight": torch.zeros(4, 2),
        "net.k_proj_moe_gen.weight": torch.zeros(4, 6),
    }
    assert _pop_new_kv_deltas(target, metadata, {}) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        target, storage_reader=reader, planner=CustomLoadPlanner(), no_dist=True
    )
    for key, expected in source.items():
        torch.testing.assert_close(target[key], expected)

    # Skipping an unrelated Linear ``delta_a.weight`` must also pass validation without triggering KV factor errors.
    skipped_target = {key: torch.zeros_like(val) for key, val in source.items()}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        skipped_target,
        storage_reader=reader,
        planner=CustomLoadPlanner(keys_to_skip_loading=["net.adapter.delta_a.weight"]),
        no_dist=True,
    )
    assert torch.count_nonzero(skipped_target["net.adapter.delta_a.weight"]) == 0
    torch.testing.assert_close(skipped_target["net.k_proj_moe_gen.weight"], source["net.k_proj_moe_gen.weight"])

    # Also verify a partial target in the same branch (e.g. loading only another key while the
    # checkpoint happens to hold unrelated raw and Linear ``delta_a`` keys) still loads without error.
    partial_target = {"net.k_proj_moe_gen.weight": torch.zeros(4, 6)}
    assert _pop_new_kv_deltas(partial_target, metadata, {}) == {}
    dcp.load(  # pyright: ignore[reportPrivateImportUsage]
        partial_target, storage_reader=reader, planner=CustomLoadPlanner(), no_dist=True
    )
    torch.testing.assert_close(partial_target["net.k_proj_moe_gen.weight"], source["net.k_proj_moe_gen.weight"])

    # Real partial Linear factors on ``v_proj_moe_gen`` must still be rejected.
    partial_kv_dir = tmp_path / "partial_linear_v_proj"
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        {
            "net.model.layers.0.self_attn.v_proj_moe_gen.weight": torch.zeros(4, 6),
            "net.model.layers.0.self_attn.v_proj_moe_gen.delta_a.weight": torch.ones(4, 2),
        },
        storage_writer=FileSystemWriter(str(partial_kv_dir)),
        no_dist=True,
    )
    partial_kv_reader = FileSystemReader(str(partial_kv_dir))
    partial_kv_planner = CustomLoadPlanner()
    partial_kv_planner.set_up_planner(
        {
            "net.model.layers.0.self_attn.v_proj_moe_gen.weight": torch.zeros(4, 6),
            "net.model.layers.0.self_attn.v_proj_moe_gen.delta_a.weight": torch.zeros(4, 2),
        },
        partial_kv_reader.read_metadata(),
    )
    with pytest.raises(ValueError, match="Partial checkpoint KV factors"):
        partial_kv_planner.create_local_plan()

    # Real legacy factors on ``v_proj_moe_gen`` must still be rejected.
    legacy_dir = tmp_path / "legacy_v_proj"
    dcp.save(  # pyright: ignore[reportPrivateImportUsage]
        {
            "net.model.layers.0.self_attn.v_proj_moe_gen.weight": torch.zeros(4, 6),
            "net.model.layers.0.self_attn.v_proj_moe_gen.delta_b": torch.ones(2, 6),
        },
        storage_writer=FileSystemWriter(str(legacy_dir)),
        no_dist=True,
    )
    legacy_reader = FileSystemReader(str(legacy_dir))
    legacy_planner = CustomLoadPlanner()
    legacy_planner.set_up_planner(
        {"net.model.layers.0.self_attn.v_proj_moe_gen.weight": torch.zeros(4, 6)},
        legacy_reader.read_metadata(),
    )
    with pytest.raises(ValueError, match="Legacy raw concatenated KV factors require checkpoint conversion"):
        legacy_planner.create_local_plan()


def test_lookalike_kv_projection_weights_and_biases_are_not_reshaped(tmp_path: Path) -> None:
    """Lookalike suffixes (e.g. ``custom_k_proj_moe_gen``) must not be reshaped and must hit DCP's shape check."""

    class _DummyAttn(nn.Module):
        head_dim: int = 4
        num_attention_heads: int = 4

        def __init__(self) -> None:
            super().__init__()
            self.k_proj_moe_gen = nn.Linear(24, 16, bias=False)

    model = nn.Module()
    model.net = _DummyAttn()

    for lookalike_key, ckpt_shape, target_shape in (
        ("net.custom_k_proj_moe_gen.weight", (4, 2), (8, 2)),
        ("net.custom_v_proj_moe_gen.bias", (4,), (8,)),
    ):
        case_dir = tmp_path / lookalike_key.replace(".", "_")
        source = {
            "net.k_proj_moe_gen.weight": torch.randn(16, 24),
            lookalike_key: torch.randn(ckpt_shape),
        }
        dcp.save(  # pyright: ignore[reportPrivateImportUsage]
            source, storage_writer=FileSystemWriter(str(case_dir)), no_dist=True
        )
        reader = FileSystemReader(str(case_dir))
        metadata = reader.read_metadata()

        state = {
            "net.k_proj_moe_gen.weight": torch.zeros(16, 24),
            lookalike_key: torch.zeros(target_shape),
        }
        _validate_kv_init(state, metadata, {"source_attention": "mha", "base_init": "preserve"}, model, [])
        assert _swap_in_checkpoint_kv_head_shapes(state, metadata, []) == {}
        assert tuple(state[lookalike_key].shape) == target_shape
        with pytest.raises((CheckpointException, RuntimeError), match="Size mismatch|size mismatch|shape"):
            dcp.load(  # pyright: ignore[reportPrivateImportUsage]
                state, storage_reader=reader, planner=CustomLoadPlanner(), no_dist=True
            )

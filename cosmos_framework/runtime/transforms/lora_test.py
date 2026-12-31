# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for :mod:`cosmos_framework.runtime.transforms.lora`.

These tests cover the LoRA injection invariants in isolation from the
production OmniMoTModel construction (which transitively imports
TransformerEngine and FSDP and is hard to set up in a unit-test environment).

## Why pre-FSDP injection (and what these tests verify)

The injector reads each target Linear's metadata (``module.weight.shape[0]``
on FSDP2 DTensors, which returns the *local* shard shape) to size
``lora_B``. Post-FSDP, with ``data_parallel_shard_degree=N``, that yields
``lora_B`` of shape ``[out_features // N, rank]`` instead of
``[out_features, rank]``, and the forward pass crashes when the adapter
output is added to the unsharded base activation. Pre-FSDP injection on
meta tensors avoids this — the injector sees the full original shapes, FSDP
later shards both base and LoRA params consistently. The shape-correctness
assertion in ``test_pre_fsdp_injection_creates_unsharded_lora_shapes`` is
the L0 guard against regressing this invariant.
"""

import pytest
import torch
import torch.nn as nn

from cosmos_framework.model.mot.complementary_kv import ComplementaryKVLinear
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import MoEExperts
from cosmos_framework.runtime.transforms.lora import (
    LoraInjectedComplementaryKVLinear,
    LoraInjectedLinear,
    apply_lora_trainable_scope,
    count_lora_modules,
    extract_lora_metadata,
    init_lora_weights_post_materialization,
    inject_lora_pre_fsdp,
    lora_b_l2_norm,
    merge_and_strip_lora_adapters_,
    merge_lora_adapters_,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_complementary_kv_lora_preserves_base_gradients_and_export() -> None:
    """Complementary K/V factors survive LoRA injection, training and adapter merging."""
    torch.manual_seed(7)
    base = ComplementaryKVLinear(4, 8, head_dim=2, rank=1, delta_lambda=0.5)
    nn.init.normal_(base.delta_a.weight)
    nn.init.normal_(base.delta_b.weight)
    original_parameters = dict(base.named_parameters())  # weight [8,4], delta_a [8,4], delta_b [4,4]
    sample = torch.randn(3, 4)  # [3,4]
    expected_base = base(sample).detach()  # [3,8]
    network = nn.ModuleDict({"k_proj_moe_gen": base})
    inject_lora_pre_fsdp(network, lora_rank=2, lora_alpha=4, lora_target_modules="k_proj_moe_gen")
    init_lora_weights_post_materialization(network)
    adapter = network["k_proj_moe_gen"]
    assert isinstance(adapter, LoraInjectedComplementaryKVLinear)
    for name, parameter in original_parameters.items():
        assert dict(adapter.named_parameters())[name] is parameter
        assert not parameter.requires_grad
    torch.testing.assert_close(adapter(sample), expected_base)
    nn.init.normal_(adapter.lora_B.weight)
    expected = expected_base + 2 * adapter.lora_B(adapter.lora_A(sample)).detach()  # [3,8]
    torch.testing.assert_close(adapter(sample), expected)
    adapter(sample).sum().backward()
    assert adapter.lora_A.weight.grad is not None
    assert adapter.lora_B.weight.grad is not None
    assert all(parameter.grad is None for parameter in original_parameters.values())
    assert merge_and_strip_lora_adapters_(network) == 1
    dense = network["k_proj_moe_gen"]
    assert isinstance(dense, ComplementaryKVLinear)
    assert dense.delta_a is base.delta_a and dense.delta_b is base.delta_b
    assert set(dense.state_dict()) == set(original_parameters)
    torch.testing.assert_close(dense(sample), expected)


def _make_toy_mot_module(in_dim: int = 64, hidden: int = 256, n_layers: int = 2) -> nn.Module:
    """Toy MoT-like module for LoRA injection tests.

    Each block has the four MoE-gen attention projections that the production
    ``lora_target_modules`` default targets, plus an unrelated Linear and a
    LayerNorm that should be left untouched by LoRA.
    """

    class _MoTAttnBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj_moe_gen = nn.Linear(in_dim, hidden, bias=False)
            self.k_proj_moe_gen = nn.Linear(in_dim, hidden, bias=False)
            self.v_proj_moe_gen = nn.Linear(in_dim, hidden, bias=False)
            self.o_proj_moe_gen = nn.Linear(hidden, in_dim, bias=False)
            self.unrelated_linear = nn.Linear(in_dim, in_dim, bias=False)
            self.norm = nn.LayerNorm(in_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            normed = self.norm(x)
            q = self.q_proj_moe_gen(normed)
            k = self.k_proj_moe_gen(normed)
            v = self.v_proj_moe_gen(normed)
            attn = q @ k.transpose(-1, -2) @ v
            return self.o_proj_moe_gen(attn) + self.unrelated_linear(x)

    class _ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MoTAttnBlock() for _ in range(n_layers)])

    return _ToyNet()


def _make_two_tower_ffn_module(in_dim: int = 32, hidden: int = 64, n_layers: int = 2) -> nn.Module:
    """Toy two-tower module where the und ``mlp`` and gen ``mlp_moe_gen`` share
    the FFN leaf names ``up_proj`` / ``down_proj``.

    Mirrors the production dense-FFN layout (``Nemotron3DenseVLMLP``) so we can
    verify that a path-qualified target (``mlp_moe_gen.up_proj``) wraps ONLY the
    generation-tower copy and leaves the understanding tower untouched.
    """

    class _DenseFFN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up_proj = nn.Linear(in_dim, hidden, bias=False)
            self.down_proj = nn.Linear(hidden, in_dim, bias=False)

    class _TwoTowerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj_moe_gen = nn.Linear(in_dim, hidden, bias=False)
            self.mlp = _DenseFFN()  # understanding tower
            self.mlp_moe_gen = _DenseFFN()  # generation tower

    class _ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TwoTowerBlock() for _ in range(n_layers)])

    return _ToyNet()


@pytest.mark.L0
class TestPathQualifiedTargets:
    """Path-qualified targets select tower-shared leaf names precisely."""

    def test_qualified_target_wraps_gen_ffn_only(self) -> None:
        with torch.device("meta"):
            net = _make_two_tower_ffn_module(in_dim=32, hidden=64, n_layers=2)

        net = inject_lora_pre_fsdp(
            net,
            lora_rank=8,
            lora_alpha=16,
            lora_target_modules="q_proj_moe_gen,mlp_moe_gen.up_proj,mlp_moe_gen.down_proj",
        )

        for layer_idx in range(2):
            block = net.layers[layer_idx]
            # Generation tower FFN + attention wrapped.
            assert isinstance(block.mlp_moe_gen.up_proj, LoraInjectedLinear)
            assert isinstance(block.mlp_moe_gen.down_proj, LoraInjectedLinear)
            assert isinstance(block.q_proj_moe_gen, LoraInjectedLinear)
            # Understanding tower FFN left as plain Linear (NOT wrapped).
            assert not isinstance(block.mlp.up_proj, LoraInjectedLinear)
            assert not isinstance(block.mlp.down_proj, LoraInjectedLinear)
            assert type(block.mlp.up_proj) is nn.Linear
            assert type(block.mlp.down_proj) is nn.Linear

        # Only gen-tower params are trainable; no und-tower FFN keys appear.
        trainable = {n for n, p in net.named_parameters() if p.requires_grad}
        assert all("lora_" in n for n in trainable)
        assert not any(n.startswith(f"layers.{i}.mlp.") for i in range(2) for n in trainable)
        # 3 targets * 2 (A,B) * 2 layers = 12 trainable LoRA params.
        assert len(trainable) == 12, f"expected 12 trainable LoRA params, got {len(trainable)}"


@pytest.mark.L0
class TestInjectLoraPreFSDP:
    """Cover the four invariants of pre-FSDP injection."""

    def test_pre_fsdp_injection_creates_unsharded_lora_shapes(self) -> None:
        """LoRA injected on meta tensors creates lora_A/lora_B with full original shapes."""
        with torch.device("meta"):
            net = _make_toy_mot_module(in_dim=64, hidden=256, n_layers=2)

        net = inject_lora_pre_fsdp(
            net,
            lora_rank=16,
            lora_alpha=32,
            lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
        )

        # Custom injector names adapters as `<module_path>.lora_A.weight`.
        # For Linear(in=64, out=256): lora_A is [r, in] = [16, 64], lora_B is [out, r] = [256, 16].
        for layer_idx in range(2):
            block = net.layers[layer_idx]
            for proj_name in ("q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen"):
                proj = getattr(block, proj_name)
                assert proj.lora_A.weight.shape == (16, 64), (
                    f"layer{layer_idx}.{proj_name}.lora_A shape = {proj.lora_A.weight.shape}"
                )
                assert proj.lora_B.weight.shape == (256, 16), (
                    f"layer{layer_idx}.{proj_name}.lora_B shape = {proj.lora_B.weight.shape}"
                )
                # Base weight key must remain `<path>.weight` (no .base_layer prefix).
                assert proj.weight.shape == (256, 64)
            # o_proj has reverse dims (in=hidden=256, out=in_dim=64)
            assert block.o_proj_moe_gen.lora_A.weight.shape == (16, 256)
            assert block.o_proj_moe_gen.lora_B.weight.shape == (64, 16)
            assert block.o_proj_moe_gen.weight.shape == (64, 256)

    def test_state_dict_keys_preserve_base_weight(self) -> None:
        """Saved state_dict keys must be ``<path>.weight``, ``<path>.lora_A.weight``,
        ``<path>.lora_B.weight`` — NO ``.base_layer.*`` prefix. This is the
        invariant that lets us load a pre-LoRA base DCP into a LoRA-wrapped
        model without a key alias or DCP rename."""
        with torch.device("meta"):
            net = _make_toy_mot_module(in_dim=32, hidden=64, n_layers=2)

        net = inject_lora_pre_fsdp(
            net,
            lora_rank=8,
            lora_alpha=16,
            lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
        )

        sd_keys = set(net.state_dict().keys())

        # No PEFT-style `.base_layer.*` keys anywhere.
        assert not any(".base_layer." in k for k in sd_keys), (
            f"unexpected .base_layer.* keys in state_dict: {[k for k in sd_keys if '.base_layer.' in k]}"
        )

        # For each target Linear we must have the original `<path>.weight`
        # key preserved plus the two new LoRA keys, for both layers.
        for layer_idx in range(2):
            for proj_name in ("q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"):
                base_key = f"layers.{layer_idx}.{proj_name}.weight"
                lora_a_key = f"layers.{layer_idx}.{proj_name}.lora_A.weight"
                lora_b_key = f"layers.{layer_idx}.{proj_name}.lora_B.weight"
                assert base_key in sd_keys, f"missing base key {base_key!r}"
                assert lora_a_key in sd_keys, f"missing lora_A key {lora_a_key!r}"
                assert lora_b_key in sd_keys, f"missing lora_B key {lora_b_key!r}"

    def test_pre_fsdp_injection_freezes_non_lora_params(self) -> None:
        """After injection, only ``lora_*`` params have requires_grad=True."""
        with torch.device("meta"):
            net = _make_toy_mot_module(in_dim=32, hidden=64, n_layers=2)

        net = inject_lora_pre_fsdp(
            net,
            lora_rank=8,
            lora_alpha=16,
            lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
        )

        trainable = {n for n, p in net.named_parameters() if p.requires_grad}
        frozen = {n for n, p in net.named_parameters() if not p.requires_grad}

        for name in trainable:
            assert "lora_" in name, f"unexpected trainable non-LoRA param: {name}"
        for name in frozen:
            assert "lora_" not in name, f"unexpected frozen LoRA param: {name}"

        # 4 target Linears * 2 LoRA matrices (A, B) * 2 layers = 16 trainable LoRA params.
        assert len(trainable) == 16, f"expected 16 trainable LoRA params, got {len(trainable)}"

    def test_invalid_rank_raises(self) -> None:
        """Non-positive lora_rank raises ValueError."""
        with torch.device("meta"):
            net = _make_toy_mot_module()
        with pytest.raises(ValueError, match="LoRA rank must be positive"):
            inject_lora_pre_fsdp(
                net,
                lora_rank=0,
                lora_alpha=8,
                lora_target_modules="q_proj_moe_gen",
            )

    def test_invalid_alpha_raises(self) -> None:
        """Non-positive lora_alpha raises ValueError."""
        with torch.device("meta"):
            net = _make_toy_mot_module()
        with pytest.raises(ValueError, match="LoRA alpha must be positive"):
            inject_lora_pre_fsdp(
                net,
                lora_rank=4,
                lora_alpha=-1,
                lora_target_modules="q_proj_moe_gen",
            )


@pytest.mark.L0
@pytest.mark.parametrize("base_dtype", [torch.float32, torch.bfloat16, torch.float16])
class TestInitLoraWeightsPostMaterialization:
    """Verify lora_A is kaiming-init non-zero, lora_B is zero, both matching base dtype after materialize."""

    def test_post_materialization_init(self, base_dtype: torch.dtype) -> None:
        with torch.device("meta"):
            net = _make_toy_mot_module(in_dim=32, hidden=64, n_layers=1)

        net = inject_lora_pre_fsdp(
            net,
            lora_rank=8,
            lora_alpha=16,
            lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
        )

        # Materialize on CPU. (Production uses cuda + a model-specific
        # init_weights; for this test we only care that LoRA init is correct
        # AFTER to_empty allocates real storage.)
        net.to_empty(device="cpu")
        # After to_empty, every param has uninitialized memory (LoRA included).
        # Cast to base_dtype to mirror production: the helper must match the
        # wrapped base weight's dtype (fp32, bf16, or fp16) so the LoRA
        # forward doesn't crash with a dtype mismatch.
        for p in net.parameters():
            p.data = p.data.to(base_dtype)

        init_lora_weights_post_materialization(net)

        lora_a_seen = lora_b_seen = 0
        for name, p in net.named_parameters():
            if "lora_A" in name:
                lora_a_seen += 1
                assert p.dtype == base_dtype, f"{name} dtype = {p.dtype} (expected {base_dtype})"
                # kaiming_uniform_ produces values in roughly [-sqrt(6/fan_in), sqrt(6/fan_in)],
                # statistically all-zero is vanishingly unlikely for >0 elements.
                assert (p != 0).any().item(), f"{name} should be kaiming-initialized, got all zeros"
            elif "lora_B" in name:
                lora_b_seen += 1
                assert p.dtype == base_dtype, f"{name} dtype = {p.dtype} (expected {base_dtype})"
                assert (p == 0).all().item(), f"{name} should be zero-initialized, got non-zero values"

        # Sanity: 4 target Linears * 1 layer = 4 lora_A and 4 lora_B params.
        assert lora_a_seen == 4 and lora_b_seen == 4, (
            f"expected 4 lora_A and 4 lora_B params, got {lora_a_seen} A / {lora_b_seen} B"
        )


@pytest.mark.L1
@pytest.mark.GPU
class TestLoRAEndToEndPipelineWithFSDP:
    """End-to-end test that mirrors :meth:`OmniMoTModel.build_net`'s ordering.

    Validates that pre-FSDP injection produces shapes that survive FSDP
    wrapping and a real forward + backward pass. Single-rank FSDP is enough
    here — the shape leak only manifests at world_size > 1, but a single-rank
    run still validates that the LoRA-augmented module forwards cleanly
    through ``fully_shard``.

    Run via torchrun:

        torchrun --nproc_per_node=1 --standalone -m pytest -v -s \\
            "projects/cosmos3/cosmos3/utils/lora_test.py::TestLoRAEndToEndPipelineWithFSDP" --L1
    """

    def test_full_pipeline_pre_fsdp_inject_then_fsdp_wrap_then_forward(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")

        import os
        import socket

        from torch.distributed._composable.fsdp import fully_shard

        if torch.distributed.is_available() and not torch.distributed.is_initialized():
            backend = "nccl"
            has_env = "RANK" in os.environ and "WORLD_SIZE" in os.environ
            if not has_env:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(("127.0.0.1", 0))
                    _, port = s.getsockname()
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
                os.environ.setdefault("MASTER_PORT", str(port))
                os.environ.setdefault("RANK", "0")
                os.environ.setdefault("WORLD_SIZE", "1")
                os.environ.setdefault("LOCAL_RANK", "0")
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            if has_env:
                torch.distributed.init_process_group(backend=backend, init_method="env://")
            else:
                torch.distributed.init_process_group(backend=backend, init_method="env://", rank=0, world_size=1)

        with torch.device("meta"):
            net = _make_toy_mot_module(in_dim=64, hidden=128, n_layers=2)

        net = inject_lora_pre_fsdp(
            net,
            lora_rank=8,
            lora_alpha=16,
            lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
        )

        # FSDP-wrap each block (mirrors ``parallelize_vfm_network``'s per-layer wrap).
        for layer in net.layers:
            fully_shard(layer)
        fully_shard(net)

        net.to_empty(device="cuda")
        # Initialize base params with a simple normal_ — production uses the
        # network's own init_weights, which we don't reimplement for the toy.
        for name, p in net.named_parameters():
            if "lora_" not in name:
                with torch.no_grad():
                    p.normal_(std=0.02)

        init_lora_weights_post_materialization(net)

        # Forward pass on a small batch. Route through each layer's forward so
        # FSDP2's pre-forward unshard hook fires; reaching into child submodules
        # (e.g. ``layer.norm(...)``) directly bypasses the hook and mixes plain
        # tensors with sharded DTensor params.
        x = torch.randn(2, 8, 64, device="cuda", dtype=torch.float32)
        out = x
        for layer in net.layers:
            out = layer(out)

        assert out.shape == x.shape, f"forward output shape mismatch: {out.shape} vs {x.shape}"
        # Backward should also succeed and only LoRA params accumulate grads.
        out.sum().backward()
        for name, p in net.named_parameters():
            if "lora_" in name:
                assert p.grad is not None, f"LoRA param {name} did not receive a grad"
            else:
                assert p.grad is None, f"non-LoRA param {name} unexpectedly received a grad"


@pytest.mark.L0
@pytest.mark.CPU
class TestExtractLoraMetadata:
    """Unit tests for ``extract_lora_metadata``."""

    def test_returns_none_when_no_lora_injected(self) -> None:
        net = _make_toy_mot_module(in_dim=32, hidden=64, n_layers=1)
        assert extract_lora_metadata(net) is None

    def test_extracts_rank_alpha_rslora_and_modules(self) -> None:
        net = _make_toy_mot_module(in_dim=32, hidden=64, n_layers=2)
        inject_lora_pre_fsdp(
            net,
            lora_rank=8,
            lora_alpha=16.5,
            lora_target_modules="q_proj_moe_gen,k_proj_moe_gen",
            lora_use_rslora=True,
        )
        meta = extract_lora_metadata(net)
        assert meta is not None
        assert meta["rank"] == 8
        assert meta["alpha"] == 16.5
        assert meta["use_rslora"] is True
        assert meta["target_leaf_modules"] == ["k_proj_moe_gen", "q_proj_moe_gen"]
        assert meta["adapter_module_count"] == 4
        assert meta["adapter_modules"] == [
            "layers.0.k_proj_moe_gen",
            "layers.0.q_proj_moe_gen",
            "layers.1.k_proj_moe_gen",
            "layers.1.q_proj_moe_gen",
        ]

    def test_rejects_heterogeneous_adapter_configs(self) -> None:
        net = _make_toy_mot_module(in_dim=32, hidden=64, n_layers=2)
        inject_lora_pre_fsdp(net, lora_rank=8, lora_alpha=16, lora_target_modules="q_proj_moe_gen")
        net.layers[1].q_proj_moe_gen._lora_alpha = 32.0
        with pytest.raises(ValueError, match="Heterogeneous LoRA"):
            extract_lora_metadata(net)


@pytest.mark.L0
@pytest.mark.CPU
class TestCountAndNormHelpers:
    """Unit tests for ``count_lora_modules`` and ``lora_b_l2_norm``."""

    def test_count_and_norm_plain_and_full_tensor_dtensor_like(self) -> None:
        net = _make_toy_mot_module(in_dim=16, hidden=32, n_layers=2)
        assert count_lora_modules(net) == 0
        assert lora_b_l2_norm(net) == 0.0

        inject_lora_pre_fsdp(net, lora_rank=4, lora_alpha=8, lora_target_modules="q_proj_moe_gen")
        init_lora_weights_post_materialization(net)
        assert count_lora_modules(net) == 2
        assert lora_b_l2_norm(net) == 0.0

        with torch.no_grad():
            for layer in net.layers:
                layer.q_proj_moe_gen.lora_B.weight.fill_(0.5)
        # 2 layers * (32 * 4) elements * 0.25 = 64.0 -> sqrt = 8.0
        assert lora_b_l2_norm(net) == pytest.approx(8.0, rel=1e-6)

        # Verify DTensor-style full_tensor() path is used without double-counting replicas.
        class _FakeDTensorParam:
            def __init__(self, full: torch.Tensor) -> None:
                self._full = full

            def detach(self) -> "_FakeDTensorParam":
                return self

            def full_tensor(self) -> torch.Tensor:
                return self._full

        class _FakeNet:
            def named_parameters(self):
                return [("layers.0.q.lora_B.weight", _FakeDTensorParam(torch.full((4, 2), 3.0)))]

        assert lora_b_l2_norm(_FakeNet()) == pytest.approx((8 * 9.0) ** 0.5, rel=1e-6)


def _make_routed_experts_module(
    hidden: int = 16, intermediate: int = 8, experts: int = 4, n_layers: int = 2
) -> nn.Module:
    """Toy two-tower module with routed experts under both towers and a dense shared expert in the generation tower.

    Mirrors the production layout: the understanding tower's ``mlp.experts`` and the generation tower's
    ``mlp_moe_gen.experts`` share the leaf name ``experts``, and the generation tower's shared expert has the
    Linear leaf names ``gate_up_proj`` / ``down_proj`` that the routed experts use for their stacked parameters.
    """

    class _SharedExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
            self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    class _SparseBlock(nn.Module):
        def __init__(self, shared: bool) -> None:
            super().__init__()
            self.gate = nn.Linear(hidden, experts, bias=False)
            self.experts = MoEExperts(hidden, intermediate, experts, 2)
            if shared:
                self.shared_expert = _SharedExpert()

    class _TwoTowerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj_moe_gen = nn.Linear(hidden, hidden, bias=False)
            self.mlp = _SparseBlock(shared=False)  # understanding tower
            self.mlp_moe_gen = _SparseBlock(shared=True)  # generation tower

    class _ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TwoTowerBlock() for _ in range(n_layers)])

    net = _ToyNet()
    for module in net.modules():
        if isinstance(module, MoEExperts):
            module.init_weights(torch.device("cpu"))
    return net


def _expert_inputs(hidden: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(5, hidden)  # [T,D]
    scores = torch.rand(5, 2)  # [T,K]
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 2], [1, 3]])  # [T,K]
    counts = torch.bincount(ids.flatten(), minlength=4).int()  # [E]
    return x, scores, ids, counts


@pytest.mark.L0
@pytest.mark.CPU
class TestRoutedExpertTargets:
    """A path-qualified target that names a routed-experts module attaches per-expert adapters to it."""

    TARGETS: str = "q_proj_moe_gen,mlp_moe_gen.experts"

    def _inject(self, net: nn.Module, targets: str | None = None) -> nn.Module:
        return inject_lora_pre_fsdp(
            net,
            lora_rank=4,
            lora_alpha=8,
            lora_target_modules=targets or self.TARGETS,
            lora_expert_rank=8,
            lora_expert_alpha=16.0,
        )

    def test_only_the_generation_tower_experts_get_adapters(self) -> None:
        net = self._inject(_make_routed_experts_module())
        for layer in net.layers:
            assert isinstance(layer.q_proj_moe_gen, LoraInjectedLinear)
            assert isinstance(layer.mlp_moe_gen.experts, MoEExperts)
            assert (layer.mlp_moe_gen.experts.lora_rank, layer.mlp_moe_gen.experts.lora_scale) == (8, 2.0)
            assert layer.mlp.experts.lora_rank == 0
            # The router and the shared expert are not targets: plain modules, frozen below.
            assert type(layer.mlp_moe_gen.gate) is nn.Linear
            assert type(layer.mlp_moe_gen.shared_expert.gate_up_proj) is nn.Linear
        trainable = sorted(name for name, parameter in net.named_parameters() if parameter.requires_grad)
        assert trainable == sorted(
            f"layers.{layer}.{name}"
            for layer in range(2)
            for name in (
                "q_proj_moe_gen.lora_A.weight",
                "q_proj_moe_gen.lora_B.weight",
                "mlp_moe_gen.experts.lora_A_gate_up",
                "mlp_moe_gen.experts.lora_B_gate_up",
                "mlp_moe_gen.experts.lora_A_down",
                "mlp_moe_gen.experts.lora_B_down",
            )
        )
        summary = net._cosmos_peft_parameter_summary
        # Per layer: Linear rank 4 on 16 -> 16 (2 * 4 * 16) and per-expert rank 8 on 4 experts (4 * 8 * (2*16 + 3*8)).
        assert summary["trainable_parameters"] == 2 * (2 * 4 * 16 + 4 * 8 * (2 * 16 + 3 * 8))
        assert summary["adapter_module_count"] == 4
        assert summary["adapter_modules"] == [
            "layers.0.mlp_moe_gen.experts",
            "layers.0.q_proj_moe_gen",
            "layers.1.mlp_moe_gen.experts",
            "layers.1.q_proj_moe_gen",
        ]

    def test_plain_leaf_name_does_not_select_routed_experts(self) -> None:
        net = self._inject(_make_routed_experts_module(), targets="q_proj_moe_gen,experts")
        assert all(module.lora_rank == 0 for module in net.modules() if isinstance(module, MoEExperts))
        assert count_lora_modules(net) == 2

    def test_shared_expert_linears_stay_selectable_next_to_routed_experts(self) -> None:
        net = self._inject(
            _make_routed_experts_module(),
            targets="mlp_moe_gen.shared_expert.gate_up_proj,mlp_moe_gen.shared_expert.down_proj,mlp_moe_gen.experts",
        )
        for layer in net.layers:
            assert isinstance(layer.mlp_moe_gen.shared_expert.gate_up_proj, LoraInjectedLinear)
            assert isinstance(layer.mlp_moe_gen.shared_expert.down_proj, LoraInjectedLinear)
            assert layer.mlp_moe_gen.experts.lora_rank == 8 and layer.mlp.experts.lora_rank == 0

    def test_routed_experts_target_requires_expert_rank_and_alpha(self) -> None:
        with pytest.raises(RuntimeError, match="set lora_expert_rank and lora_expert_alpha"):
            inject_lora_pre_fsdp(
                _make_routed_experts_module(), lora_rank=4, lora_alpha=8, lora_target_modules=self.TARGETS
            )

    def test_routed_experts_alone_are_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one Linear target"):
            self._inject(_make_routed_experts_module(), targets="mlp_moe_gen.experts")

    def test_init_merge_and_strip_follow_the_per_expert_adapters(self) -> None:
        torch.manual_seed(21)
        net = self._inject(_make_routed_experts_module())
        init_lora_weights_post_materialization(net)
        experts = net.layers[0].mlp_moe_gen.experts
        assert float(experts.lora_B_gate_up.abs().max()) == 0.0 and float(experts.lora_A_gate_up.abs().max()) > 0.0
        assert lora_b_l2_norm(net) == 0.0
        with torch.no_grad():
            for layer in net.layers:
                layer.mlp_moe_gen.experts.lora_B_gate_up.fill_(0.5)  # [4,8,16]
        # 2 layers * (4 * 8 * 16) elements * 0.25 = 256.0 -> sqrt = 16.0
        assert lora_b_l2_norm(net) == pytest.approx(16.0, rel=1e-6)
        inputs = _expert_inputs()
        with torch.no_grad():
            adapted_output = experts(*inputs)  # [T,D]
        base_before = experts.gate_up_proj.detach().clone()  # [E,2I,D]
        assert merge_and_strip_lora_adapters_(net) == 4
        assert count_lora_modules(net) == 0 and extract_lora_metadata(net) is None
        assert not any("lora_" in name for name, _ in net.named_parameters())
        assert not torch.equal(experts.gate_up_proj, base_before)
        with torch.no_grad():
            torch.testing.assert_close(experts(*inputs), adapted_output, rtol=1e-5, atol=1e-6)

    def test_merge_without_strip_counts_the_routed_experts(self) -> None:
        net = self._inject(_make_routed_experts_module())
        init_lora_weights_post_materialization(net)
        assert merge_lora_adapters_(net) == 4
        assert count_lora_modules(net) == 4

    def test_trainable_scope_is_restored_for_the_per_expert_factors(self) -> None:
        net = self._inject(_make_routed_experts_module())
        for parameter in net.parameters():
            parameter.requires_grad_(True)
        summary = apply_lora_trainable_scope(net, lora_target_modules=self.TARGETS)
        assert summary["trainable_parameter_tensors"] == 2 * (2 + 4)
        assert not net.layers[0].mlp_moe_gen.experts.gate_up_proj.requires_grad
        assert not net.layers[0].mlp_moe_gen.gate.weight.requires_grad
        assert net.layers[0].mlp_moe_gen.experts.lora_A_down.requires_grad

    def test_metadata_records_the_per_expert_adapters_separately(self) -> None:
        net = self._inject(_make_routed_experts_module())
        meta = extract_lora_metadata(net)
        assert meta is not None
        assert (meta["rank"], meta["alpha"], meta["adapter_module_count"]) == (4, 8.0, 2)
        assert meta["adapter_modules"] == ["layers.0.q_proj_moe_gen", "layers.1.q_proj_moe_gen"]
        assert (meta["expert_rank"], meta["expert_alpha"], meta["expert_adapter_module_count"]) == (8, 16.0, 2)
        assert meta["expert_adapter_modules"] == ["layers.0.mlp_moe_gen.experts", "layers.1.mlp_moe_gen.experts"]
        net.layers[1].mlp_moe_gen.experts.lora_alpha = 32.0
        with pytest.raises(ValueError, match="Heterogeneous per-expert LoRA"):
            extract_lora_metadata(net)

    def test_metadata_has_no_expert_fields_without_per_expert_adapters(self) -> None:
        net = self._inject(_make_routed_experts_module(), targets="q_proj_moe_gen")
        meta = extract_lora_metadata(net)
        assert meta is not None and "expert_rank" not in meta and "expert_adapter_modules" not in meta

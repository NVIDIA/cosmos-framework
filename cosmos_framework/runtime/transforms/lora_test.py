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

from cosmos_framework.runtime.transforms.lora import (
    LoraInjectedLinear,
    init_lora_weights_post_materialization,
    inject_lora_pre_fsdp,
)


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

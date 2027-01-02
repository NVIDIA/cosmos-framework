# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from cosmos_framework.model.mot import network as network_mod
from cosmos_framework.model.mot.network import (
    Cosmos3VFMNetwork,
    _moe_gate_weight_and_bias,
    _unwrap_layer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _WrappedLayer(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self._orig_mod = torch.nn.Module()
        self._orig_mod._checkpoint_wrapped_module = inner


def _make_layer(
    post_attn_gen: torch.Tensor,
    *,
    wrapped: bool = False,
    num_experts: int = 4,
) -> torch.nn.Module:
    channels = post_attn_gen.shape[0]
    layer = torch.nn.Module()
    layer.post_attention_layernorm_moe_gen = torch.nn.Module()
    layer.post_attention_layernorm_moe_gen.weight = torch.nn.Parameter(post_attn_gen.clone())  # [C]
    mlp = torch.nn.Module()
    mlp.gate = torch.nn.Linear(channels, num_experts, bias=False, dtype=post_attn_gen.dtype)
    mlp.gate.weight.data.fill_(9.0)  # [E,C]
    mlp.register_buffer("expert_bias", torch.full((num_experts,), 0.05, dtype=post_attn_gen.dtype))  # [E]
    layer.mlp_moe_gen = _WrappedLayer(mlp) if wrapped else mlp
    return _WrappedLayer(layer) if wrapped else layer


def _make_network(
    channels: int = 8,
    dtype: torch.dtype = torch.float32,
    *,
    wrapped: bool = True,
) -> Cosmos3VFMNetwork:
    layers = torch.nn.ModuleList(
        [
            _make_layer(
                (torch.arange(channels, dtype=torch.float32) + 1.0 + float(idx * 10)).to(dtype),  # [C]
                wrapped=wrapped,
            )
            for idx in range(9)
        ]
    )
    root: Any = object.__new__(Cosmos3VFMNetwork)
    torch.nn.Module.__init__(root)
    root.language_model = torch.nn.Module()
    root.language_model.model = torch.nn.Module()
    root.language_model.model.layers = layers
    return root


def _layer_weight(layer: torch.nn.Module) -> torch.nn.Parameter:
    return getattr(_unwrap_layer(layer).post_attention_layernorm_moe_gen, "weight")


def _layer_mlp(layer: torch.nn.Module) -> Any:
    return _unwrap_layer(getattr(_unwrap_layer(layer), "mlp_moe_gen"))


def test_bf16_averaging_runs_in_fp32_and_preserves_parameter_identity_and_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    net = _make_network(channels=4, dtype=torch.bfloat16)
    layers = net.language_model.model.layers
    target_param = _layer_weight(layers[6])
    target_param.data.zero_()
    # Four neighbors where sequential bf16 accumulation drops the small terms (ULP at 100 is 0.5 -> 100 + 0.25 == 100
    # in bf16 -> mean 25.0), whereas fp32 accumulation yields 100.75 / 4 = 25.1875 -> 25.25 in bf16.
    neighbors = (4, 5, 7, 8)
    _layer_weight(layers[4]).data.copy_(torch.tensor([100.0, 200.0, 400.0, 800.0], dtype=torch.bfloat16))
    for idx in (5, 7, 8):
        _layer_weight(layers[idx]).data.copy_(torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.bfloat16))

    bf16_tensors = [_layer_weight(layers[idx]).detach().clone() for idx in neighbors]
    bf16_accum = bf16_tensors[0].clone()
    for tensor in bf16_tensors[1:]:
        bf16_accum = bf16_accum + tensor
    bf16_naive_avg = bf16_accum / len(neighbors)
    expected = torch.stack([t.float() for t in bf16_tensors], dim=0).mean(dim=0).to(torch.bfloat16)
    assert not torch.equal(expected, bf16_naive_avg)

    stacked_dtypes: list[torch.dtype] = []
    real_stack = torch.stack

    def _spy_stack(tensors: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = real_stack(tensors, *args, **kwargs)
        stacked_dtypes.append(out.dtype)
        return out

    monkeypatch.setattr(torch, "stack", _spy_stack)
    net.warm_start_post_attention_norm(target_layer=6, neighbor_layers=neighbors)

    assert stacked_dtypes == [torch.float32]
    assert _layer_weight(layers[6]) is target_param
    assert target_param.dtype == torch.bfloat16
    torch.testing.assert_close(target_param, expected, rtol=0, atol=0)


def test_freeze_post_attention_norm_disables_grad_and_reports_previous_state() -> None:
    net = _make_network(channels=4)
    target = _layer_weight(net.language_model.model.layers[6])
    target.grad = torch.ones_like(target)

    assert net.freeze_post_attention_norm(target_layer=6) is True
    assert target.requires_grad is False
    assert target.grad is None
    assert _layer_weight(net.language_model.model.layers[5]).requires_grad is True
    assert net.freeze_post_attention_norm(target_layer=6) is False


def test_reinit_moe_gen_gate_handles_missing_expert_bias_bf16_dtype_and_seed_determinism() -> None:
    net_a = _make_network(channels=6, dtype=torch.bfloat16)
    target_mlp_a = _layer_mlp(net_a.language_model.model.layers[6])
    del target_mlp_a.expert_bias  # Missing expert_bias attribute must be tolerated.
    gate_param_a = target_mlp_a.gate.weight

    assert net_a.reinit_moe_gen_gate(target_layer=6, std=0.02, seed=42) is False

    expected_a = (
        torch.randn(
            tuple(gate_param_a.shape), generator=torch.Generator(device="cpu").manual_seed(42), dtype=torch.float32
        )
        * 0.02
    ).to(torch.bfloat16)
    assert target_mlp_a.gate.weight is gate_param_a
    assert gate_param_a.dtype == torch.bfloat16
    torch.testing.assert_close(gate_param_a, expected_a, rtol=0, atol=0)

    # Same seed with expert_bias explicitly None produces bit-identical weights; different seed diverges.
    net_b = _make_network(channels=6, dtype=torch.bfloat16)
    target_mlp_b = _layer_mlp(net_b.language_model.model.layers[6])
    del target_mlp_b.expert_bias
    target_mlp_b.expert_bias = None
    assert net_b.reinit_moe_gen_gate(target_layer=6, std=0.02, seed=42) is False
    assert torch.equal(target_mlp_b.gate.weight, gate_param_a)

    net_c = _make_network(channels=6, dtype=torch.bfloat16)
    assert net_c.reinit_moe_gen_gate(target_layer=6, std=0.02, seed=99) is True
    target_mlp_c = _layer_mlp(net_c.language_model.model.layers[6])
    assert not torch.equal(target_mlp_c.gate.weight, gate_param_a)
    torch.testing.assert_close(target_mlp_c.expert_bias, torch.zeros_like(target_mlp_c.expert_bias), rtol=0, atol=0)

    with pytest.raises(ValueError, match="std must be positive"):
        net_c.reinit_moe_gen_gate(target_layer=6, std=0.0)


def test_unwrap_layer_and_validation_errors() -> None:
    inner = torch.nn.Module()
    ckpt_outer = torch.nn.Module()
    ckpt_outer._checkpoint_wrapped_module = torch.nn.Module()
    ckpt_outer._checkpoint_wrapped_module._orig_mod = inner
    assert _unwrap_layer(ckpt_outer) is inner
    assert _unwrap_layer(inner) is inner

    net = _make_network(channels=4)
    with pytest.raises(ValueError, match="neighbor_layers must not be empty"):
        net.warm_start_post_attention_norm(target_layer=6, neighbor_layers=())
    with pytest.raises(ValueError, match="target_layer 6 must not appear in neighbor_layers"):
        net.warm_start_post_attention_norm(target_layer=6, neighbor_layers=(5, 6, 7))

    # Non-Parameter weight raises TypeError.
    target_norm = _unwrap_layer(net.language_model.model.layers[6]).post_attention_layernorm_moe_gen
    del target_norm.weight
    target_norm.register_buffer("weight", torch.zeros(4))
    with pytest.raises(TypeError, match="Expected Parameter at post_attention_layernorm_moe_gen.weight"):
        net.warm_start_post_attention_norm(target_layer=6, neighbor_layers=(5, 7))

    # Shape mismatch between neighbor and target raises ValueError and leaves target untouched.
    net = _make_network(channels=4)
    before = _layer_weight(net.language_model.model.layers[6]).detach().clone()
    _unwrap_layer(net.language_model.model.layers[7]).post_attention_layernorm_moe_gen.weight = torch.nn.Parameter(
        torch.ones(6)
    )
    with pytest.raises(ValueError, match="Layer 7 norm shape/type does not match layer 6"):
        net.warm_start_post_attention_norm(target_layer=6, neighbor_layers=(5, 7))
    torch.testing.assert_close(_layer_weight(net.language_model.model.layers[6]), before, rtol=0, atol=0)


def test_moe_gate_unwrap_and_validation_errors() -> None:
    net = _make_network(channels=4)
    target_layer = net.language_model.model.layers[6]
    target_mlp = _layer_mlp(target_layer)
    orig_gate = target_mlp.gate
    target_mlp.gate = _WrappedLayer(orig_gate)

    gate_weight, expert_bias = _moe_gate_weight_and_bias(target_layer)
    assert gate_weight is orig_gate.weight
    assert expert_bias is target_mlp.expert_bias

    # Non-Parameter gate.weight raises TypeError.
    del orig_gate.weight
    orig_gate.register_buffer("weight", torch.zeros(4, 4))
    with pytest.raises(TypeError, match="Expected Parameter at mlp_moe_gen.gate.weight"):
        net.reinit_moe_gen_gate(target_layer=6)

    # Non-Tensor expert_bias raises TypeError.
    net_bad_bias = _make_network(channels=4)
    bad_mlp = _layer_mlp(net_bad_bias.language_model.model.layers[6])
    del bad_mlp.expert_bias
    bad_mlp.expert_bias = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(TypeError, match="Expected Tensor or None at mlp_moe_gen.expert_bias"):
        net_bad_bias.reinit_moe_gen_gate(target_layer=6)


def test_reinit_gate_cuda_mesh_device_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CUDA DTensor mesh resolution passes cuda:<current_device> to distribute_tensor."""
    net = _make_network(channels=4)
    target_mlp = _layer_mlp(net.language_model.model.layers[6])
    gate_local = torch.full((2, 4), 9.0, dtype=torch.float32)

    class _FakeCudaDTensorParam(torch.nn.Parameter):
        device_mesh = SimpleNamespace(device_type="cuda")
        placements = (Replicate(), Shard(0))

        def __new__(cls, data: torch.Tensor) -> "_FakeCudaDTensorParam":
            return super().__new__(cls, data, requires_grad=True)

        def to_local(self) -> torch.Tensor:
            return gate_local

    fake_param = _FakeCudaDTensorParam(torch.zeros((4, 4), dtype=torch.float32))
    target_mlp.gate.weight = fake_param

    recorded: dict[str, Any] = {}

    class _FakeShardedDTensor:
        def __init__(self, local: torch.Tensor) -> None:
            self._local = local

        def to_local(self) -> torch.Tensor:
            return self._local

    def _fake_distribute_tensor(tensor: torch.Tensor, *, device_mesh: Any, placements: Any) -> _FakeShardedDTensor:
        recorded["mesh"] = device_mesh
        recorded["placements"] = placements
        return _FakeShardedDTensor(tensor[:2].clone())

    monkeypatch.setattr(network_mod, "DTensor", _FakeCudaDTensorParam)
    monkeypatch.setattr(
        network_mod,
        "get_local_tensor_if_DTensor",
        lambda t: t.to_local() if isinstance(t, _FakeCudaDTensorParam) else t,
    )
    monkeypatch.setattr(network_mod, "distribute_tensor", _fake_distribute_tensor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)

    real_tensor_to = torch.Tensor.to

    def _patched_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        device = kwargs.get("device")
        if isinstance(device, torch.device) and device.type == "cuda":
            recorded["to_device"] = device
            recorded["to_dtype"] = kwargs.get("dtype")
            kwargs = dict(kwargs)
            kwargs["device"] = torch.device("cpu")
        return real_tensor_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _patched_to)

    assert net.reinit_moe_gen_gate(target_layer=6, std=0.05, seed=11) is True

    assert recorded["to_device"] == torch.device("cuda", 3)
    assert recorded["to_dtype"] == torch.float32
    assert recorded["mesh"] is fake_param.device_mesh
    assert recorded["placements"] == fake_param.placements
    expected_full = (
        torch.randn((4, 4), generator=torch.Generator(device="cpu").manual_seed(11), dtype=torch.float32) * 0.05
    )
    torch.testing.assert_close(gate_local, expected_full[:2], rtol=0, atol=0)
    torch.testing.assert_close(target_mlp.expert_bias, torch.zeros_like(target_mlp.expert_bias), rtol=0, atol=0)


def _run_dtensor_warm_start(rank: int, rendezvous_dir: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(Path(rendezvous_dir) / "rendezvous").as_uri(),
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=20),
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2))
        placements = [Replicate(), Shard(0)]
        layers = []
        for idx, values in enumerate(([2.0, 4.0, 6.0, 8.0], [-1.0, -1.0, -1.0, -1.0], [10.0, 12.0, 14.0, 16.0])):
            full = torch.tensor(values, dtype=torch.float32)  # [4]
            sharded = distribute_tensor(full, mesh, placements)  # [4]
            layer = torch.nn.Module()
            layer.post_attention_layernorm_moe_gen = torch.nn.Module()
            layer.post_attention_layernorm_moe_gen.weight = torch.nn.Parameter(sharded)  # [4]
            mlp = torch.nn.Module()
            mlp.gate = torch.nn.Module()
            full_gate = torch.full((4, 6), 5.0, dtype=torch.float32)  # [4,6]
            mlp.gate.weight = torch.nn.Parameter(distribute_tensor(full_gate, mesh, placements))  # [4,6]
            bias = (
                distribute_tensor(torch.full((4,), 0.05, dtype=torch.float32), mesh, placements)
                if idx == 2
                else torch.full((4,), 0.05, dtype=torch.float32)
            )
            mlp.register_buffer("expert_bias", bias)  # [4]
            layer.mlp_moe_gen = mlp
            layers.append(layer)
        root: Any = object.__new__(Cosmos3VFMNetwork)
        torch.nn.Module.__init__(root)
        root.language_model = torch.nn.Module()
        root.language_model.model = torch.nn.Module()
        root.language_model.model.layers = torch.nn.ModuleList(layers)

        root.warm_start_post_attention_norm(target_layer=1, neighbor_layers=(0, 2))
        assert root.reinit_moe_gen_gate(target_layer=1, std=0.02, seed=7) is True

        updated = root.language_model.model.layers[1].post_attention_layernorm_moe_gen.weight
        assert isinstance(updated, DTensor)
        full_updated = updated.full_tensor()  # [4]
        expected = torch.tensor([6.0, 8.0, 10.0, 12.0], dtype=torch.float32)  # [4]
        torch.testing.assert_close(full_updated, expected)

        updated_gate = root.language_model.model.layers[1].mlp_moe_gen.gate.weight
        assert isinstance(updated_gate, DTensor)
        expected_gate = (
            torch.randn((4, 6), generator=torch.Generator(device="cpu").manual_seed(7), dtype=torch.float32) * 0.02
        )  # [4,6]
        torch.testing.assert_close(updated_gate.full_tensor(), expected_gate)
        shard_idx = rank % 2
        torch.testing.assert_close(
            updated_gate.to_local(),
            expected_gate[shard_idx * 2 : (shard_idx + 1) * 2],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            root.language_model.model.layers[1].mlp_moe_gen.expert_bias,
            torch.zeros((4,), dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            root.language_model.model.layers[0].mlp_moe_gen.gate.weight.full_tensor(),
            torch.full((4, 6), 5.0, dtype=torch.float32),
            rtol=0,
            atol=0,
        )

        # Also verify DTensor-sharded expert_bias zeroing on layer 2.
        assert root.reinit_moe_gen_gate(target_layer=2, std=0.02, seed=9) is True
        updated_bias = root.language_model.model.layers[2].mlp_moe_gen.expert_bias
        assert isinstance(updated_bias, DTensor)
        torch.testing.assert_close(updated_bias.full_tensor(), torch.zeros((4,), dtype=torch.float32), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def _run_dtensor_mismatch_errors(rank: int, rendezvous_dir: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(Path(rendezvous_dir) / "rendezvous_mismatch").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        mesh = init_device_mesh("cpu", (2,))

        def _build(weights: list[torch.Tensor]) -> Cosmos3VFMNetwork:
            layers = []
            for weight in weights:
                layer = torch.nn.Module()
                layer.post_attention_layernorm_moe_gen = torch.nn.Module()
                layer.post_attention_layernorm_moe_gen.weight = torch.nn.Parameter(weight)
                layers.append(layer)
            root: Any = object.__new__(Cosmos3VFMNetwork)
            torch.nn.Module.__init__(root)
            root.language_model = torch.nn.Module()
            root.language_model.model = torch.nn.Module()
            root.language_model.model.layers = torch.nn.ModuleList(layers)
            return root

        sharded = distribute_tensor(torch.ones(4), mesh, [Shard(0)])
        replicated = distribute_tensor(torch.ones(4), mesh, [Replicate()])

        with pytest.raises(ValueError, match="Layer 2 norm sharding does not match layer 1"):
            _build([sharded, sharded.clone(), replicated]).warm_start_post_attention_norm(1, (0, 2))
        with pytest.raises(ValueError, match="Layer 2 norm sharding does not match layer 1"):
            _build([sharded, sharded.clone(), torch.ones(4)]).warm_start_post_attention_norm(1, (0, 2))
        with pytest.raises(ValueError, match="Layer 2 norm shape/type does not match layer 1"):
            _build([torch.ones(4), torch.ones(4), sharded]).warm_start_post_attention_norm(1, (0, 2))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU DTensor test requires Gloo")
def test_warm_start_handles_sharded_dtensor_parameters(tmp_path: Path) -> None:
    mp.spawn(_run_dtensor_warm_start, args=(str(tmp_path),), nprocs=4, join=True)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU DTensor test requires Gloo")
def test_warm_start_rejects_mismatched_dtensor_sharding_or_types(tmp_path: Path) -> None:
    mp.spawn(_run_dtensor_mismatch_errors, args=(str(tmp_path),), nprocs=2, join=True)

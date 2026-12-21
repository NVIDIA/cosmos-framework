# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""TP projection against vLLM's real parameter loaders, without a GPU allocation."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterable
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.comm.weight_shard_reload import ShardReload
from cosmos_framework.posttrain.comm.weight_shards import (
    WeightShardPlan,
    encode,
    trace_weight_shards,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
pytest.importorskip("vllm")


def test_expert_projection_writes_noncontiguous_slices_into_reused_slot() -> None:
    experts, width, hidden = 8, 6, 12
    source = torch.arange(experts * width * hidden, dtype=torch.float32).view(experts, width, hidden)  # [E,M,H]
    parts = []
    for expert in range(experts):
        parts.append(
            dict(
                ops=encode(
                    [
                        ("unbind", (0,), ()),
                        ("__getitem__", (expert,), ()),
                        ("transpose", (0, 1), ()),
                        ("narrow", (0, 3, 3), ()),
                    ]
                ),
                shape=[3, width],
            )
        )
    plan = WeightShardPlan({"experts": dict(shape=list(source.shape), dtype=str(source.dtype), parts=parts)})
    count = experts * 3 * width
    slot = torch.full((count + 2,), -1.0)  # [shard_numel+2], sentinels detect boundary writes
    for delta in (0, 7):
        changed = source + delta  # [E,M,H]
        plan.project_into({"experts": changed}, {"experts": slot[1:-1]})
        expected = changed[:, :, 3:6].transpose(1, 2).reshape(-1)  # [shard_numel]
        torch.testing.assert_close(slot[1:-1], expected, rtol=0, atol=0)
        assert slot[0] == slot[-1] == -1
    # One shared unbind, rather than one E-view tuple for each expert.
    nodes, _ = plan._program("experts")
    assert sum(op == "unbind" for _, op, _, _ in nodes) == 1


class LoaderModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 250) -> None:
        super().__init__()
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

        self.qkv = QKVParallelLinear(16, 4, 8, 2, bias=False, params_dtype=torch.float32)
        self.mlp = MergedColumnParallelLinear(16, [32, 32], bias=False, params_dtype=torch.float32)
        self.down = RowParallelLinear(32, 16, bias=False, params_dtype=torch.float32)
        self.embedding = VocabParallelEmbedding(vocab_size, 16, params_dtype=torch.float32)
        self.norm = torch.nn.Parameter(torch.zeros(16))  # [H]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:  # tensors: [*full_shape]
        loaded = set()
        for name, tensor in weights:  # tensor: [*full_shape]
            if name == "ignored":
                continue
            if name in {"q", "k", "v"}:
                self.qkv.weight.weight_loader(self.qkv.weight, tensor, name)
                loaded.add("qkv.weight")
            elif name in {"gate", "up"}:
                self.mlp.weight.weight_loader(self.mlp.weight, tensor, 0 if name == "gate" else 1)
                loaded.add("mlp.weight")
            elif name == "down":
                self.down.weight.weight_loader(self.down.weight, tensor)
                loaded.add("down.weight")
            elif name == "embedding":
                self.embedding.weight.weight_loader(self.embedding.weight, tensor)
                loaded.add("embedding.weight")
            else:
                self.norm.data.copy_(tensor)  # [H], replicated parameter
                loaded.add("norm")
        return loaded


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("full_witness", [False, True])
def test_native_qkv_gqa_mlp_row_and_replicated_loaders(
    rank: int, monkeypatch: pytest.MonkeyPatch, full_witness: bool
) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.model_loader.reload.layerwise import (
        LAYERWISE_INFO,
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=rank, world_size=4))
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        model = LoaderModel()
    shapes = {
        "q": (32, 16),
        "k": (8, 16),
        "v": (8, 16),
        "gate": (32, 16),
        "up": (32, 16),
        "down": (16, 32),
        "norm": (16,),
        "ignored": (4, 8),
        "embedding": (250, 16),
    }
    source = {
        name: torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) + index
        for index, (name, shape) in enumerate(shapes.items())
    }  # values: [*full_shape]
    plan = [[(name, tuple(tensor.shape), str(tensor.dtype))] for name, tensor in sorted(source.items())]
    with torch.no_grad():
        model.load_weights(source.items())
        expected = {name: tensor.clone() for name, tensor in model.named_parameters()}  # values: [*local_shape]
        if rank == 3:
            model.embedding.weight[-6:].fill_(9)  # [padding_rows,H], make planning writes observable
        before_plan = {name: tensor.clone() for name, tensor in model.named_parameters()}  # values: [*local_shape]
        record_metadata_for_reloading(model)
        reload = ShardReload(("q",) if full_witness else ())
        shard_plan = trace_weight_shards(model, plan, reload=reload)
        # Planning cannot alter live storage, even where the loader normally zeroes padding.
        assert all(torch.equal(parameter, before_plan[name]) for name, parameter in model.named_parameters())
        projected = shard_plan.project(source)  # values: [shard_numel]
        assert shard_plan.entries["ignored"]["parts"] == []
        assert projected["ignored"].numel() == source["ignored"].numel()
        assert projected["q"].numel() == source["q"].numel() // (1 if full_witness else 4)
        assert projected["k"].numel() == source["k"].numel() // (
            1 if full_witness else 2
        )  # KV heads replicated across pairs of TP ranks
        assert projected["down"].numel() == source["down"].numel() // 4
        assert projected["norm"].numel() == source["norm"].numel()
        if full_witness:
            assert all(not shard_plan.entries[name]["parts"] and not reload.owns(name) for name in ("q", "k", "v"))
        assert not shard_plan.entries["embedding"]["parts"]  # padded vocabulary stays native

        def load(named: list[tuple[str, torch.Tensor]]) -> None:  # values: [shard_numel] or [full_numel]
            remaining, _ = reload.load(named, shard_plan)
            if remaining:
                model.load_weights(remaining)

        for _ in range(2):
            initialize_layerwise_reload(model)
            projected = shard_plan.project(source)  # values: [shard_numel] or [full_numel]
            completed_source = weakref.ref(projected["down"])
            load([(name, projected.pop(name)) for name in ("q", "down")])
            gc.collect()
            # Sharded Q is copied immediately without retaining its source; the witnessed
            # full layer uses native buffering until K/V arrive.
            assert bool(LAYERWISE_INFO[model.qkv].loaded_weights) == full_witness
            assert completed_source() is None
            if not full_witness:
                with pytest.raises(RuntimeError, match="layer incomplete"):
                    reload.require_complete()
            load(list(projected.items()))
            reload.require_complete()
            finalize_layerwise_reload(model, None)
            assert all(torch.equal(parameter, expected[name]) for name, parameter in model.named_parameters())
        altered = WeightShardPlan({**shard_plan.entries, "q": {**shard_plan.entries["q"], "shape": [16, 32]}})
        with pytest.raises(ValueError, match="metadata changed"):
            altered.project({"q": source["q"]})


def test_padding_only_vocab_rank_uses_full_native_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=3, world_size=4))
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        model = LoaderModel(vocab_size=48)
    source = torch.arange(48 * 16, dtype=torch.float32).reshape(48, 16)  # [vocab,H]
    plan = [[("embedding", tuple(source.shape), str(source.dtype))]]
    with torch.no_grad():
        model.embedding.weight.fill_(9)  # [padded_vocab/TP,H], expose writes during negotiation
        before = model.embedding.weight.clone()  # [padded_vocab/TP,H]
        from vllm.model_executor.model_loader.reload.layerwise import record_metadata_for_reloading

        record_metadata_for_reloading(model)
        reload = ShardReload()
        shard_plan = trace_weight_shards(model, plan, reload=reload)
        assert shard_plan.entries["embedding"]["parts"] == []
        torch.testing.assert_close(model.embedding.weight, before, rtol=0, atol=0)
        # Full-weight fallback invokes the native loader, which initializes this padding-only rank.
        projected = shard_plan.project({"embedding": source})  # values: [full_numel]
        remaining, loaded = reload.load(list(projected.items()), shard_plan)
        assert not loaded
        model.load_weights(remaining)
        assert torch.count_nonzero(model.embedding.weight).item() == 0


@pytest.mark.parametrize("fail", [False, True])
def test_planning_restores_repacked_kernel_storage_even_on_failure(fail: bool) -> None:
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    class Repacked(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(32, dtype=torch.float32).reshape(4, 8))  # [O,H]

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:  # tensors: [O,H]
            for name, tensor in weights:
                assert self.weight.shape == (4, 8)
                getattr(self.weight, "weight_loader", default_weight_loader)(self.weight, tensor)  # [O,H]
                if fail:
                    raise NotImplementedError("unsupported later loader operation")
            return {"weight"}

    model = Repacked()
    record_metadata_for_reloading(model)
    initialize_layerwise_reload(model)
    finalize_layerwise_reload(model, None)  # leaves deferred-loader wrappers on saved meta tensors
    model.weight.data = model.weight.data.view(2, 2, 2, 4)  # [kernel_group,block,row,col]
    original = model.weight
    before = model.weight.detach().clone()  # [kernel_group,block,row,col]
    plan = [[("weight", (4, 8), "torch.float32")]]
    if fail:
        with pytest.raises(NotImplementedError, match="later loader"):
            trace_weight_shards(model, plan, reload=ShardReload())
    else:
        result = trace_weight_shards(model, plan, reload=ShardReload())
        assert result.entries["weight"]["parts"][0]["shape"] == [4, 8]
    assert model.weight is original and torch.equal(model.weight, before)


def test_reversed_engine_gpus_decline_shards_before_planning(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from unittest.mock import Mock

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    gpu_uuids = ["actor-gpu-0", "actor-gpu-1"]
    source = torch.arange(32 * 16, dtype=torch.float32).reshape(32, 16)  # [Q,H]
    plan = [[("q", tuple(source.shape), str(source.dtype))]]
    for rank in range(2):
        monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=rank, world_size=2))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(uuid=gpu_uuids[1 - rank])
        )
        worker = PosttrainWeightExtension()
        model_lookup = Mock(side_effect=AssertionError("mismatched GPU binding must decline before native planning"))
        monkeypatch.setattr(worker, "_posttrain_model", model_lookup)
        assert json.loads(worker.posttrain_plan_weight_shards(plan, gpu_uuids)) is None
        model_lookup.assert_not_called()
        # Full tensors remain correct under reordered devices: the native loader selects by TP rank.
        with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
            model = LoaderModel()
        with torch.no_grad():
            model.load_weights([("q", source)])
        torch.testing.assert_close(model.qkv.weight[:16], source.chunk(2)[rank], rtol=0, atol=0)


def test_scatter_coverage_rejects_overlapping_copies() -> None:
    from cosmos_framework.posttrain.comm.weight_shard_reload import _Copy

    layer = torch.nn.Linear(4, 4, bias=False)
    # Copied numel equals the full parameter, but both inputs overwrite its first half.
    first = _Copy("weight", 0, (2, 4), (4, 1), 0)
    assert not ShardReload._complete(layer, {"a": [first], "b": [first]})
    second = _Copy("weight", 0, (2, 4), (4, 1), 8)
    assert ShardReload._complete(layer, {"a": [first], "b": [second]})


def test_untraceable_copy_only_reverts_its_whole_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=1, world_size=4))
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        model = LoaderModel()
    native = getattr(model.mlp.weight, "weight_loader")

    def convert(param: torch.Tensor, source: torch.Tensor, index: int) -> None:
        # Arithmetic is a valid native load, but cannot be a sender-side view operation.
        native(param, -source if index == 1 else source, index)

    monkeypatch.setattr(model.mlp.weight, "weight_loader", convert)
    source = {
        "gate": torch.arange(512, dtype=torch.float32).view(32, 16),
        "up": torch.ones(32, 16),
        "down": torch.arange(512, dtype=torch.float32).view(16, 32),
    }
    buckets = [[(k, tuple(v.shape), str(v.dtype))] for k, v in source.items()]
    with torch.no_grad():
        model.load_weights(source.items())
        expected = {k: t.clone() for k, t in model.named_parameters() if k in {"mlp.weight", "down.weight"}}
        record_metadata_for_reloading(model)
        reload = ShardReload()
        plan = trace_weight_shards(model, buckets, reload=reload)
        assert reload.owns("down")
        assert all(
            not reload.owns(k) and plan.entries[k]["fallback_reason"] == "unsupported_loader_op" for k in ("gate", "up")
        )
        for name in expected:
            model.get_parameter(name).zero_()
        projected = plan.project(source)
        initialize_layerwise_reload(model)
        for k, v in projected.items():
            remaining, _ = reload.load([(k, v)], plan)
            if remaining:
                model.load_weights(remaining)
        reload.require_complete()
        finalize_layerwise_reload(model, None)
        for name, tensor in expected.items():
            torch.testing.assert_close(model.get_parameter(name), tensor, atol=0, rtol=0)

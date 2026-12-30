# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Opt-in Hopper MegaMoE checks on H200 against an independent native oracle.

Single-GPU tests cover the kernel alone and under fullgraph compile:

COSMOS_MOE_GPU_TEST=1 pytest -s -q cosmos_framework/model/reasoner/qwen3_vl_moe/routed_experts/flash_infer_hopper_gpu_test.py

The four-rank test loads real Diffusers and DCP checkpoints under FSDP/HSDP. Both
write canonical rows; each rank then reorders its shard of ``gate_up_proj`` in place
into the kernel's row order, so FSDP gathers kernel-ordered rows and forward never
repacks:

TMPDIR=<node-local scratch> COSMOS_MOE_GPU_TEST=1 torchrun --standalone --nproc-per-node=4 -m pytest -s -q \
    --noconftest -o addopts= cosmos_framework/model/reasoner/qwen3_vl_moe/routed_experts/flash_infer_hopper_gpu_test.py
"""

import copy
import gc
import json
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot, load_diffusers_weights
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.inference.loading.mot import reconfigure_moe_backend
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import create_text_experts
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import (
    backends,
    flash_infer_hopper,
    native,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer_hopper import (
    interleave_gate_up,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer_hopper_test import (
    PublishedExperts,
    published_snapshot,
    write_snapshot,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    MoEExperts,
    configure_moe,
)

pytestmark = [
    pytest.mark.GPU,
    pytest.mark.L1,
    pytest.mark.skipif(
        os.environ.get("COSMOS_MOE_GPU_TEST") != "1"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0),
        reason="Opt-in pinned SM90 environment required",
    ),
]
# Each launch runs only its own tests: plain pytest the single-GPU ones, a four-rank torchrun the FSDP/HSDP one.
_SINGLE_PROCESS = pytest.mark.skipif(os.environ.get("WORLD_SIZE", "1") != "1", reason="Single-process test")
_FOUR_RANKS = pytest.mark.skipif(os.environ.get("WORLD_SIZE") != "4", reason="Four-rank torchrun required")


@_SINGLE_PROCESS
@pytest.mark.parametrize("compiled", [False, True])
def test_hopper_reorders_loaded_rows_without_forward_packing(compiled: bool, tmp_path: Path) -> None:
    config = Qwen3VLMoeTextConfig(hidden_size=256, moe_intermediate_size=128, num_experts=8, num_experts_per_tok=2)
    module = create_text_experts(config).to(device="cuda", dtype=torch.bfloat16).eval()
    # Construction stays native on every GPU; the published loader applies the requested backend.
    assert isinstance(module, MoEExperts) and module.backend_config.backend == "native"
    model = PublishedExperts([module]).requires_grad_(False)
    generator = torch.Generator().manual_seed(42)
    weights = {
        name: (0.02 * torch.randn(parameter.shape, generator=generator)).to(torch.bfloat16)
        for name, parameter in model.named_parameters()
    }  # network key -> canonical [E,2I,D] / [E,D,I], at the init_weights scale
    canonical = {name.rsplit(".", 1)[1]: weight.cuda() for name, weight in weights.items()}  # [E,2I,D], [E,D,I]
    try:
        load_diffusers_weights(model, write_snapshot(tmp_path, weights))
        # The loaders' own call: apply the explicit backend, then reorder the loaded canonical rows.
        reconfigure_moe_backend(model, CompileConfig(), "flash_infer_hopper_mega_moe")
        assert module.backend_config == MoEBackendConfig("flash_infer_hopper_mega_moe")
        assert isinstance(module._hopper, flash_infer_hopper.HopperRuntime)
        storage = [(id(parameter), parameter.data_ptr()) for parameter in module.parameters()]
        with torch.no_grad():
            forward = torch.compile(module, fullgraph=True, dynamic=False) if compiled else module
            with (
                patch.object(backends, "pack_weights", side_effect=AssertionError("Forward weight packing")),
                patch.object(flash_infer_hopper, "interleave_gate_up", side_effect=AssertionError("Forward reorder")),
            ):
                for tokens in (65, 257, 65):
                    x = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)  # [T,D]
                    ids = torch.rand(tokens, 8, device="cuda").topk(2).indices  # [T,K]
                    scores = torch.rand(tokens, 2, device="cuda").softmax(-1)  # [T,K]
                    counts = torch.bincount(ids.flatten(), minlength=8).int()  # [E]
                    expected = native.naive(
                        canonical["gate_up_proj"], canonical["down_proj"], module.act_fn, x, scores, ids
                    )  # [T,D]
                    actual = forward(x, scores, ids, counts)  # [T,D]
                    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03125)
                    assert module.selected_backend == "flash_infer_hopper_mega_moe"
            assert storage == [(id(parameter), parameter.data_ptr()) for parameter in module.parameters()]
    finally:
        module.close()
        torch.compiler.reset()


@_SINGLE_PROCESS
@torch.no_grad()
@pytest.mark.parametrize("compiled", [False, True])
def test_hopper_masks_padding_and_reuses_workspaces(compiled: bool) -> None:
    torch.manual_seed(42)
    module = MoEExperts(256, 128, 8, 2, backend_config=MoEBackendConfig("flash_infer_hopper_mega_moe"))
    module = module.to(device="cuda", dtype=torch.bfloat16).eval()
    module.init_weights(torch.device("cuda"))
    gate_up_proj = module.gate_up_proj.detach().clone()  # [E,2I,D], canonical rows for the native oracle
    assert module.reconfigure_moe_backend(module.backend_config)
    runtime = module._hopper
    assert isinstance(runtime, flash_infer_hopper.HopperRuntime)
    try:
        for tokens in (65, 257, 65):
            print(json.dumps({"event": "hopper_tokens", "tokens": tokens, "compiled": compiled}), flush=True)
            forward = torch.compile(module, fullgraph=True, dynamic=False) if compiled else module
            for _ in range(2):
                x = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)  # [T,D]
                ids = torch.rand(tokens, 8, device="cuda").topk(2).indices  # [T,K]
                scores = torch.rand(tokens, 2, device="cuda").softmax(-1)  # [T,K]
                mask = torch.arange(tokens, device="cuda") < tokens - 3  # [T]
                counts = torch.bincount(ids[mask].flatten(), minlength=8).int()  # [E]
                clean_x = torch.where(mask[:, None], x, 0)  # [T,D]
                clean_scores = torch.where(mask[:, None], scores, 0)  # [T,K]
                expected = native.naive(
                    gate_up_proj, module.down_proj, module.act_fn, clean_x, clean_scores, ids
                )  # [T,D]
                x[~mask] = float("nan")  # [3,D]
                scores[~mask] = float("nan")  # [3,K]
                ids[~mask] = -1  # [3,K]
                actual = forward(x, scores, ids, counts, mask)  # [T,D]
                error = (actual.float() - expected.float()).norm() / expected.float().norm()  # scalar
                print(
                    json.dumps(
                        {
                            "event": "hopper_correctness",
                            "tokens": tokens,
                            "compiled": compiled,
                            "relative_l2": error.item(),
                        }
                    ),
                    flush=True,
                )
                assert error.item() < 0.02
                torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03125)
                assert torch.count_nonzero(actual[-3:]) == 0
                assert module.selected_backend == "flash_infer_hopper_mega_moe"
                previous = actual.clone()  # [T,D]
                forward(x, scores, ids, counts, mask)  # [T,D], must not overwrite returned output
                torch.testing.assert_close(actual, previous, rtol=0, atol=0)
            with pytest.raises(ValueError, match="prepared BF16"):
                module(x.to(torch.float16), scores, ids, counts, mask)  # [T,D], dtype must match the fake contract
            torch.compiler.reset()
        assert len(runtime._workspaces) == 2  # one exact-shape workspace per token count, reused on return to 65
    finally:
        module.close()


@_SINGLE_PROCESS
@torch.no_grad()
@pytest.mark.parametrize("tokens", [257, 44161])
def test_hopper_ultra_geometry(tokens: int) -> None:
    """Production expert dimensions with independent routed-output comparisons."""
    module = MoEExperts(4096, 1536, 128, 8, backend_config=MoEBackendConfig("flash_infer_hopper_mega_moe"))
    module = module.to(device="cuda", dtype=torch.bfloat16).eval()
    module.init_weights(torch.device("cuda"))
    gate_up_proj = module.gate_up_proj.detach().clone()  # [E,2I,D], canonical rows for the native oracle
    assert module.reconfigure_moe_backend(module.backend_config)
    try:
        print(json.dumps({"event": "hopper_ultra_tokens", "tokens": tokens}), flush=True)
        x = torch.randn(tokens, 4096, device="cuda", dtype=torch.bfloat16)  # [T,D]
        ids = torch.rand(tokens, 128, device="cuda").topk(8).indices  # [T,K]
        scores = torch.rand(tokens, 8, device="cuda").softmax(-1)  # [T,K]
        counts = torch.bincount(ids.flatten(), minlength=128).int()  # [E]
        # The existing independent grouped-MM implementation avoids a [T,K,D,I]
        # dense reference allocation at Ultra dimensions.
        expected = native.grouped_mm(gate_up_proj, module.down_proj, x, scores, ids, counts, None)  # [T,D], SiLU
        actual = module(x, scores, ids, counts)  # [T,D]
        error = (actual.float() - expected.float()).norm() / expected.float().norm()  # scalar
        print(
            json.dumps({"event": "hopper_ultra_correctness", "tokens": tokens, "relative_l2": error.item()}), flush=True
        )
        assert error.item() < 0.02
        assert torch.isfinite(actual).all()
    finally:
        module.close()


_Geometry = tuple[int, int, int, int]  # hidden, intermediate, experts, top-k


@pytest.fixture(scope="module")
def distributed_runtime() -> Iterator[None]:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    assert dist.get_world_size() == 4
    yield
    dist.barrier()
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def shared_snapshot(
    distributed_runtime: None,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Callable[[_Geometry, dict[str, torch.Tensor]], DiffusersSnapshot]]:
    """Rank 0 publishes each geometry's seeded weights once; every rank reads the same files.

    Each test still compares every loaded shard against its own weights, so a stale
    cached snapshot fails rather than passing silently.
    """
    root = [str(tmp_path_factory.mktemp("hopper_snapshots")) if dist.get_rank() == 0 else ""]
    dist.broadcast_object_list(root, src=0)
    published: dict[_Geometry, DiffusersSnapshot] = {}

    def snapshot(geometry: _Geometry, weights: dict[str, torch.Tensor]) -> DiffusersSnapshot:
        if geometry not in published:
            path = Path(root[0]) / "_".join(map(str, geometry))
            if dist.get_rank() == 0:
                write_snapshot(path, weights)
            dist.barrier()
            published[geometry] = published_snapshot(path, list(weights))
        return published[geometry]

    yield snapshot
    dist.barrier()
    if dist.get_rank() == 0:
        shutil.rmtree(root[0], ignore_errors=True)


def _local_slice(parameter: DTensor, full: torch.Tensor) -> torch.Tensor:  # global [E,...] -> this rank's [E/s,...]
    shape, offset = compute_local_shape_and_global_offset(
        tuple(parameter.shape), parameter.device_mesh, parameter.placements
    )
    return full[tuple(slice(start, start + size) for start, size in zip(offset, shape, strict=True))]


@_FOUR_RANKS
@pytest.mark.no_xdist
@pytest.mark.parametrize("loader", ["diffusers", "dcp"])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("mesh_shape", [(4,), (2, 2)], ids=["fsdp", "hsdp"])
@pytest.mark.parametrize("geometry", [(2048, 768, 128, 8), (4096, 1536, 128, 8)], ids=["super", "ultra"])
def test_loaded_kernel_rows_match_native_under_fsdp_without_forward_packing(
    loader: str,
    compiled: bool,
    mesh_shape: tuple[int, ...],
    geometry: _Geometry,
    shared_snapshot: Callable[[_Geometry, dict[str, torch.Tensor]], DiffusersSnapshot],
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    torch.manual_seed(42)
    hidden, _, num_experts, top_k = geometry
    experts = [MoEExperts(*geometry, backend_config=MoEBackendConfig("flash_infer_hopper_mega_moe")) for _ in range(2)]
    model = PublishedExperts(experts).to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    for module in experts:
        module.init_weights(torch.device("cuda"))
    reference = copy.deepcopy(model)
    configure_moe(reference, MoEBackendConfig("native"))
    weights = {name: parameter.detach() for name, parameter in reference.named_parameters()}  # full canonical
    snapshot = shared_snapshot(geometry, weights)
    # Exercise both FSDP sharding and HSDP replication/sharding, compiling before
    # fully_shard, in the same order as the production transformer pipeline.
    mesh_names = ("shard",) if len(mesh_shape) == 1 else ("replicate", "shard")
    mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=mesh_names)
    for index, layer in enumerate(model.layers):
        if compiled:
            compiled_layer = torch.compile(layer, fullgraph=True, dynamic=False)
            assert isinstance(compiled_layer, nn.Module)
            layer = compiled_layer
            model.layers[index] = layer
        fully_shard(layer, mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=True)
    checkpoint = [str(tmp_path_factory.mktemp("dcp")) if dist.get_rank() == 0 else ""]
    dist.broadcast_object_list(checkpoint, src=0)
    if loader == "dcp":
        # A training checkpoint: every rank saves its canonical shards through torch.distributed.checkpoint.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                assert isinstance(parameter, DTensor)
                parameter.to_local().copy_(_local_slice(parameter, weights[name.replace("._orig_mod", "")]))
        dcp.save(model.state_dict(), checkpoint_id=checkpoint[0])
    with torch.no_grad():
        for parameter in model.parameters():
            assert isinstance(parameter, DTensor)
            parameter.to_local().fill_(float("nan"))  # every loaded value must come from the checkpoint
    # Both formats load canonical rows in place; each rank then reorders its local expert shard.
    if loader == "dcp":
        dcp.load(model.state_dict(), checkpoint_id=checkpoint[0])
    else:
        load_diffusers_weights(model, snapshot)
    reconfigure_moe_backend(model, CompileConfig(), "flash_infer_hopper_mega_moe")
    runtime = experts[0]._hopper
    assert isinstance(runtime, flash_infer_hopper.HopperRuntime) and experts[1]._hopper is runtime
    for name, parameter in model.named_parameters():
        assert isinstance(parameter, DTensor)
        name = name.replace("._orig_mod", "")
        full = interleave_gate_up(weights[name]) if name.endswith("gate_up_proj") else weights[name]
        assert torch.equal(parameter.to_local().view(torch.int16), _local_slice(parameter, full).view(torch.int16))
    storage = [(id(p), p.to_local().data_ptr(), p.shape) for p in model.parameters() if isinstance(p, DTensor)]
    inputs = []
    forward_relative_l2: list[float] = []
    with torch.no_grad():
        for tokens in (65, 257, 513):
            x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)  # [T,D]
            ids = torch.rand(tokens, num_experts, device="cuda").topk(top_k).indices  # [T,K]
            scores = torch.full((tokens, top_k), 1 / top_k, device="cuda")  # [T,K]
            mask = torch.arange(tokens, device="cuda") < tokens - 3  # [T]
            counts = torch.bincount(ids[mask].flatten(), minlength=num_experts).int()  # [E]
            x[~mask] = float("nan")  # [3,D]
            scores[~mask] = float("nan")  # [3,K]
            ids[~mask] = -1  # [3,K]
            inputs.append((x, scores, ids, counts, mask))
        expected = [reference(*values).clone() for values in inputs]  # 3x[T,D], independent native oracle
        torch.compiler.reset()
        with (
            patch.object(backends, "pack_weights", side_effect=AssertionError("Packing during forward")),
            patch.object(flash_infer_hopper, "interleave_gate_up", side_effect=AssertionError("Reorder in forward")),
        ):
            for index in (0, 1, 2, 0, 1, 2):
                actual = model(*inputs[index])  # [T,D]
                difference = actual.float() - expected[index].float()  # [T,D]
                error = difference.norm() / expected[index].float().norm().clamp_min(1e-12)  # scalar
                forward_relative_l2.append(error.item())
                assert error.item() < 0.02
                torch.testing.assert_close(actual, expected[index], rtol=0.03, atol=0.03125)
                assert torch.count_nonzero(actual[-3:]) == 0
        assert len(runtime._workspaces) == 3
        assert storage == [
            (id(p), p.to_local().data_ptr(), p.shape) for p in model.parameters() if isinstance(p, DTensor)
        ]
        assert all(module._packed is None and module._prepared is None for module in experts)
        assert all(module.selected_backend == "flash_infer_hopper_mega_moe" for module in experts)
    print(
        json.dumps(
            {
                "event": "loaded_hopper_fsdp_pass",
                "rank": dist.get_rank(),
                "loader": loader,
                "compiled": compiled,
                "geometry": geometry,
                "mesh_shape": mesh_shape,
                "forward_packing_calls": 0,
                "hopper_matches_native": True,
                "forward_relative_l2": forward_relative_l2,
            }
        ),
        flush=True,
    )
    for module in experts:
        module.close()
    dist.barrier()
    if dist.get_rank() == 0:
        shutil.rmtree(checkpoint[0], ignore_errors=True)
    del model, reference, inputs, expected, weights
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()

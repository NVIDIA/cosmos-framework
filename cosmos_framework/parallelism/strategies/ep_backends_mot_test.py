# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""MoT training over every expert-parallel communication backend.

Trains a two-layer Cosmos3 VFM MoT network (Qwen3-VL-30B-A3B shapes: 128 experts per tower, top-8)
with the production parallelization -- EP over all ranks, FSDP, full activation checkpointing,
optionally torch.compile -- for a few steps, with the understanding tower frozen as in diffusion
training. Every backend must reproduce the ``all_to_all`` run's losses, expert gradients and
updated weights from identical initial weights.

Run on one node (HybridEP is skipped when its library is not installed):
    torchrun --standalone --nproc_per_node=4 -m pytest --L1 --GPU -q \
        cosmos_framework/parallelism/strategies/ep_backends_mot_test.py
"""

import importlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM
from cosmos_framework.model.mot.unified_mot import Qwen3VLMoeMoTConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import MoEExperts
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.ep_backends import (
    ExpertParallelBackendConfig,
    close_ep_backends,
    local_experts,
    static_capacity_experts,
)
from cosmos_framework.parallelism.strategies.expert_parallel import ExpertParallelExperts
from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network, parallelize_model
from cosmos_framework.tools.moe.validate_moe_model import make_input

pytestmark = [pytest.mark.L1, pytest.mark.GPU]

NUM_LAYERS = 2
NUM_STEPS = 3
MAX_TOKENS_PER_RANK = 1024  # well above the longest und or gen stream of the inputs below
LEARNING_RATE = 1e-2
# Two all_to_all runs from the same weights and inputs (the all_to_all case below) measured up to
# 4e-2 apart in an expert gradient and 5e-3 in the trained weights, so the bounds sit a few times
# above that run-to-run floor.
GRAD_TOLERANCE = 1e-1
WEIGHT_TOLERANCE = 2e-2
LOSS_TOLERANCE = 2e-2
_REQUIRED_MODULE = {"hybrid_ep": "deep_ep", "cudnn_mok": "cudnn.moe_ep.cutemok"}


@dataclass
class TrainingRun:
    losses: list[float]  # this rank's loss per step
    first_grads: dict[str, torch.Tensor]  # trainable expert parameter name -> local gradient after step 0
    final_params: dict[str, torch.Tensor]  # trainable parameter name -> local shard after the last step


def _require(backend: str) -> None:
    if backend == "cudnn_mok" and torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}:
        pytest.skip("CuTe MoK requires Blackwell SM100/SM103")
    module_name = _REQUIRED_MODULE.get(backend)
    if module_name is not None:
        pytest.importorskip(module_name)
    if backend == "hybrid_ep" and not hasattr(importlib.import_module("deep_ep"), "HybridEPBuffer"):
        pytest.skip("deep_ep without HybridEPBuffer (build DeepEP's hybrid-ep branch)")


def _local(tensor: torch.Tensor) -> torch.Tensor:  # [*shape] -> this rank's shard
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _relative_diff(actual: torch.Tensor, reference: torch.Tensor) -> float:  # both [*shape]
    actual, reference = actual.float(), reference.float()
    return ((actual - reference).norm() / reference.norm().clamp_min(1e-12)).item()


@pytest.fixture(scope="module")
def world() -> Iterator[int]:
    # torchrun sets TORCHELASTIC_RUN_ID; a cluster launcher may set RANK (and a shared MASTER_PORT) on its own.
    if "TORCHELASTIC_RUN_ID" not in os.environ or int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("Requires a torchrun multi-GPU launch")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    if 128 % dist.get_world_size():
        pytest.skip("128 experts must divide across the ranks")
    yield dist.get_world_size()
    # The trainer's teardown path: library EP state goes first, through the pre-destroy hooks.
    distributed.destroy_process_group()


def _build(backend: str, sync_free: bool, compile_enabled: bool) -> Cosmos3VFMNetwork:
    config_path = Path(
        "cosmos_framework/model/reasoner/qwen3_vl_moe/configs/Qwen3-VL-30B-A3B-Instruct.json"
    )
    config_dict = json.loads(config_path.read_text())
    config_dict["text_config"]["num_hidden_layers"] = NUM_LAYERS
    mot_config = Qwen3VLMoeMoTConfig(config_dict=config_dict, include_visual=False, gen_moe_top_k=8)
    with torch.device("meta"):
        # The MoT family's constructor, which binds the network's sequence-packing collaborators.
        model = build_cosmos3_vfm_network(
            Qwen3VLMoeTextForCausalLM(mot_config),
            Cosmos3VFMNetworkConfig(
                vlm_config=mot_config,
                latent_channel_size=16,
                latent_patch_size=2,
                latent_downsample_factor=8,
                max_latent_h=256,
                max_latent_w=256,
                max_latent_t=32,
                enable_input_bias=False,
                vision_gen=True,
                joint_attn_implementation="two_way",
            ),
        ).to(dtype=torch.bfloat16)
    # Diffusion training freezes the pretrained understanding tower: its MoE layers still run EP
    # dispatch in every forward, without needing gradients.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("moe_gen" in name or not name.startswith("language_model."))
    dims = ParallelDims(world_size=dist.get_world_size(), ep=dist.get_world_size(), dp_shard=-1)
    dims.build_meshes("cuda")
    # The MoT family's production policy, as the trainer runs it (context-parallel installers,
    # sequence-execution and reasoner-generation bindings).
    model = parallelize_model(
        model,
        parallel_dims=dims,
        compile_config=CompileConfig(enabled=compile_enabled, compiled_region="all"),
        ac_config=ActivationCheckpointingConfig(mode="full"),
        ep_backend_config=ExpertParallelBackendConfig(
            backend=backend, max_tokens_per_rank=MAX_TOKENS_PER_RANK, sync_free=sync_free
        ),
    )
    model.to_empty(device="cuda")
    model.init_weights(buffer_device=torch.device("cuda"))
    model.train()
    # Compiled training runs every EP transport's expert step compiled: the default host-synced region
    # and, for HybridEP, the static-capacity region that sync-free dispatch hands its SiLU experts.
    transports = [module.transport for module in model.modules() if isinstance(module, ExpertParallelExperts)]
    assert transports
    for transport in transports:
        for name, eager in (
            ("local_experts_fn", local_experts),
            ("static_capacity_experts_fn", static_capacity_experts),
        ):
            if hasattr(transport, name):
                installed = getattr(transport, name)
                assert (installed is not eager) == compile_enabled, f"{type(transport).__name__}.{name}"
    if backend == "hybrid_ep":
        assert all(hasattr(transport, "static_capacity_experts_fn") for transport in transports)
    return model


def _train(model: Cosmos3VFMNetwork, initial: dict[str, torch.Tensor]) -> TrainingRun:
    """Load ``initial`` (local shards by name), then train ``NUM_STEPS`` steps with plain SGD."""
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            _local(parameter).copy_(initial[name])
    expert_names = [
        f"{module_name}.{weight}"
        for module_name, module in model.named_modules()
        if isinstance(module, MoEExperts) and "moe_gen" in module_name
        for weight in ("gate_up_proj", "down_proj")
    ]
    assert len(expert_names) == 2 * NUM_LAYERS and all(name in trainable for name in expert_names)
    optimizer = torch.optim.SGD(list(trainable.values()), lr=LEARNING_RATE)
    rank = dist.get_rank()
    losses: list[float] = []
    first_grads: dict[str, torch.Tensor] = {}
    for step in range(NUM_STEPS):
        # Token counts differ across ranks and steps, as packed batches do.
        torch.manual_seed(1000 * step + rank)
        packed = make_input(batch=1 + (rank + step) % 2, side=12 + 4 * ((rank + step) % 3))
        optimizer.zero_grad(set_to_none=True)
        output = model(packed_seq=packed)
        loss = sum(pred.float().square().mean() for pred in output["preds_vision"])  # scalar
        loss.backward()
        losses.append(loss.item())
        if step == 0:
            first_grads = {name: _local(trainable[name].grad).float().clone() for name in expert_names}
        optimizer.step()
    torch.cuda.synchronize()
    final_params = {name: _local(p).detach().float().clone() for name, p in trainable.items()}
    return TrainingRun(losses, first_grads, final_params)


_REFERENCE: dict[bool, tuple[dict[str, torch.Tensor], TrainingRun]] = {}


def _reference(compile_enabled: bool) -> tuple[dict[str, torch.Tensor], TrainingRun]:
    """Initial local shards and the ``all_to_all`` run from them (built once per compile mode)."""
    if compile_enabled not in _REFERENCE:
        torch.manual_seed(0)
        model = _build("all_to_all", sync_free=True, compile_enabled=compile_enabled)
        initial = {name: _local(p).detach().clone() for name, p in model.named_parameters()}
        _REFERENCE[compile_enabled] = (initial, _train(model, initial))
        del model
    return _REFERENCE[compile_enabled]


@pytest.mark.parametrize(
    ("backend", "sync_free", "compile_enabled"),
    [
        pytest.param(
            backend,
            sync_free,
            compile_enabled,
            id=f"{backend}-{'sync_free' if sync_free else 'host_synced'}-{'compiled' if compile_enabled else 'eager'}",
        )
        for compile_enabled in (False, True)
        # all_to_all against a fresh all_to_all run: the run-to-run noise floor of the comparison.
        for backend in ("all_to_all", "hybrid_ep", "cudnn_mok")
        for sync_free in ((True, False) if not compile_enabled and backend == "hybrid_ep" else (True,))
    ],
)
def test_mot_training_matches_all_to_all(world: int, backend: str, sync_free: bool, compile_enabled: bool) -> None:
    _require(backend)
    initial, reference = _reference(compile_enabled)
    model = _build(backend, sync_free=sync_free, compile_enabled=compile_enabled)
    run = _train(model, initial)
    del model
    rank = dist.get_rank()
    label = f"[{backend} sync_free={sync_free} compile={compile_enabled} rank {rank}]"
    for step, (loss, expected) in enumerate(zip(run.losses, reference.losses, strict=True)):
        assert abs(loss - expected) <= LOSS_TOLERANCE * abs(expected), f"{label} step {step} loss {loss} vs {expected}"
    worst_grad = max(_relative_diff(run.first_grads[n], g) for n, g in reference.first_grads.items())
    assert worst_grad < GRAD_TOLERANCE, f"{label} expert gradient relative diff {worst_grad}"
    worst_param = max(_relative_diff(run.final_params[n], p) for n, p in reference.final_params.items())
    assert worst_param < WEIGHT_TOLERANCE, f"{label} trained weights relative diff {worst_param}"
    if rank == 0:
        print(f"\n{label} losses {run.losses} | grad {worst_grad:.1e} | weights {worst_param:.1e}", flush=True)
    dist.barrier()
    close_ep_backends()  # release the library state per configuration

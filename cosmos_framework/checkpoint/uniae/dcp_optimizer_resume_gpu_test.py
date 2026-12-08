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

"""Distributed CUDA regression for exact lazy FusedAdam DCP resume."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter

pytest.importorskip("transformer_engine", reason="Transformer Engine is required for GPU optimizer resume tests")

from cosmos_framework.checkpoint.uniae.checkpoint_optimizer import _OptimizerDcpLoadProxy
from cosmos_framework.checkpoint.uniae.checkpointer import TokenizerDistributedCheckpointer
from cosmos_framework.configs.base.experiment.tokenizer.imaginaire_config import (
    TokenizerCheckpointConfig,
)
from cosmos_framework.configs.core.config import JobConfig
from cosmos_framework.trainer.optimization.tokenizer.fused_adam import FusedAdam
from cosmos_framework.trainer.optimization.tokenizer.uniae_batched_muon_with_aux_adamw import (
    BatchedMuonWithAuxAdamW,
)

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


class _DropoutModel(torch.nn.Module):
    """Tiny FP32 model with one intentionally lazy parameter.

    FP32 mirrors training, where the parameter is the master copy the optimizer steps and
    reduced precision only appears in autocast compute.
    """

    def __init__(self) -> None:
        super().__init__()
        self.input = torch.nn.Linear(7, 11)
        self.dropout = torch.nn.Dropout(p=0.25)
        self.output = torch.nn.Linear(11, 5)
        self.unused = torch.nn.Parameter(torch.full((3,), 0.125))  # [3]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # inputs: [B,7], returns [B,5]
        hidden = torch.nn.functional.gelu(self.input(inputs))  # [B,11]
        hidden = self.dropout(hidden)  # [B,11]
        return self.output(hidden)  # [B,5]


class _AlternatingBranchModel(torch.nn.Module):
    """Tiny model whose accumulation microbatches activate disjoint branches."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = torch.nn.Linear(32, 32)
        self.semantic = torch.nn.Sequential(
            torch.nn.Linear(32, 32),
            torch.nn.GELU(),
            torch.nn.Linear(32, 32),
        )
        self.reconstruction = torch.nn.Sequential(
            torch.nn.Linear(32, 32),
            torch.nn.GELU(),
            torch.nn.Linear(32, 32),
        )

    def forward(self, inputs: torch.Tensor, *, task: str) -> torch.Tensor:  # inputs: [B,32], returns [B,32]
        hidden = torch.nn.functional.gelu(self.shared(inputs))  # [B,32]
        if task == "semantic":
            return self.semantic(hidden)  # [B,32]
        if task == "reconstruction":
            return self.reconstruction(hidden)  # [B,32]
        raise ValueError(f"Unknown alternating-branch task {task!r}.")


def _build_fused_optimizer(model: _DropoutModel, *, adam_w_mode: bool = True) -> FusedAdam:
    """Build two named production-style FusedAdam parameter groups."""
    return FusedAdam(
        [
            {
                "params": [*model.input.parameters(), model.unused],
                "lr": 2.0e-3,
                "weight_decay": 0.01,
                "name": "input",
            },
            {
                "params": list(model.output.parameters()),
                "lr": 7.0e-4,
                "weight_decay": 0.02,
                "name": "output",
            },
        ],
        betas=(0.8, 0.93),
        eps=1.0e-7,
        adam_w_mode=adam_w_mode,
    )


def _build_batched_muon_optimizer(model: _AlternatingBranchModel) -> BatchedMuonWithAuxAdamW:
    """Build the production optimizer family for an alternating-branch test model."""
    optimizer = BatchedMuonWithAuxAdamW(
        model.parameters(),
        lr=1.0e-4,
        muon_momentum=0.95,
        muon_lr_scale=0.2,
        ns_steps=5,
        nesterov=True,
        weight_decay=0.01,
        adam_betas=(0.9, 0.95),
        eps=1.0e-5,
        use_distributed=True,
        capturable=False,
        max_dense_muon_ns_matrices=4,
    )
    optimizer.categorize_params(model)
    return optimizer


def _assert_nested_exact(actual: Any, expected: Any, *, path: str = "root") -> None:
    """Compare every optimizer/model leaf exactly, including device and dtype."""
    if torch.is_tensor(expected):
        assert torch.is_tensor(actual), f"{path}: expected tensor, got {type(actual).__name__}"
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda message: f"{path}: {message}")
        assert actual.dtype == expected.dtype, f"{path}: dtype mismatch"
        assert actual.device == expected.device, f"{path}: device mismatch"
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dictionary"
        assert set(actual) == set(expected), f"{path}: keys differ"
        for key in expected:
            _assert_nested_exact(actual[key], expected[key], path=f"{path}[{key!r}]")
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected)), f"{path}: sequence type differs"
        assert len(actual) == len(expected), f"{path}: sequence length differs"
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
            _assert_nested_exact(actual_value, expected_value, path=f"{path}[{index}]")
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _run_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:  # inputs: [B,7], targets: [B,5], returns []
    optimizer.zero_grad(set_to_none=True)
    predictions = model(inputs)  # [B,5]
    loss = torch.nn.functional.mse_loss(predictions.float(), targets.float())  # []
    loss.backward()
    optimizer.step()
    scheduler.step()
    return loss.detach().clone()  # []


def _run_alternating_window(
    model_ddp: torch.nn.parallel.DistributedDataParallel,
    optimizer: BatchedMuonWithAuxAdamW,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    semantic_inputs: torch.Tensor,
    semantic_targets: torch.Tensor,
    reconstruction_inputs: torch.Tensor,
    reconstruction_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one no-sync semantic plus sync reconstruction accumulation window."""
    optimizer.zero_grad(set_to_none=True)
    with model_ddp.no_sync():
        semantic_predictions = model_ddp(semantic_inputs, task="semantic")  # [B,32]
        semantic_loss = torch.nn.functional.mse_loss(semantic_predictions, semantic_targets)  # []
        (semantic_loss / 2.0).backward()
    reconstruction_predictions = model_ddp(reconstruction_inputs, task="reconstruction")  # [B,32]
    reconstruction_loss = torch.nn.functional.mse_loss(  # []
        reconstruction_predictions,
        reconstruction_targets,
    )
    (reconstruction_loss / 2.0).backward()
    optimizer.step()
    scheduler.step()
    return semantic_loss.detach().clone(), reconstruction_loss.detach().clone()


def _checkpoint_config(*, async_enabled: bool) -> TokenizerCheckpointConfig:
    """Create a strict local DCP configuration with deduplicated loads."""
    return TokenizerCheckpointConfig(
        dcp_async_mode_enabled=async_enabled,
        dcp_load_dedup=True,
        strict_resume=True,
        load_path="",
        load_training_state=False,
        load_path_overrides_resume=False,
    )


def test_four_rank_async_fused_adam_resume_is_exact() -> None:
    """Async DCP must exactly restore fresh FusedAdam state and continued RNG trajectory."""
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Run with torchrun --standalone --nproc-per-node=4 for the distributed resume gate.")
    artifact_root_env = os.environ.get("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT")
    if artifact_root_env is None:
        pytest.skip("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT must name a private shared test directory.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
    os.environ["IMAGINAIRE_OUTPUT_ROOT"] = str(Path(artifact_root_env).resolve())
    job = JobConfig(project="tokenizer_tests", group="dcp_optimizer", name="four_rank_async")

    torch.manual_seed(1_700 + rank)
    reference_model = _DropoutModel().to(device=device, dtype=torch.float32)
    reference_ddp = torch.nn.parallel.DistributedDataParallel(
        reference_model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=True,
    )
    reference_optimizer = _build_fused_optimizer(reference_model)
    reference_scheduler = torch.optim.lr_scheduler.StepLR(reference_optimizer, step_size=2, gamma=0.8)
    reference_scaler = torch.amp.GradScaler("cuda", enabled=False)
    input_generator = torch.Generator().manual_seed(2_900 + rank)
    inputs = [
        torch.randn(6, 7, generator=input_generator).to(device=device, dtype=torch.float32) for _ in range(6)
    ]  # 6 x [B,7]
    targets = [
        torch.randn(6, 5, generator=input_generator).to(device=device, dtype=torch.float32) for _ in range(6)
    ]  # 6 x [B,5]

    for step in range(3):
        _run_step(reference_ddp, reference_optimizer, reference_scheduler, inputs[step], targets[step])
    checkpoint_model_state = copy.deepcopy(reference_model.state_dict())
    checkpoint_optimizer_state = copy.deepcopy(reference_optimizer.state_dict())
    checkpoint_scheduler_state = copy.deepcopy(reference_scheduler.state_dict())
    checkpoint_cpu_rng = torch.get_rng_state().clone()  # [R]
    checkpoint_cuda_rng = torch.cuda.get_rng_state(device).clone()  # [R]
    assert len(checkpoint_optimizer_state["state"]) == 4
    for state in checkpoint_optimizer_state["state"].values():
        assert set(state) == {"exp_avg", "exp_avg_sq"}
        assert state["exp_avg"].dtype == torch.float32
        assert state["exp_avg_sq"].dtype == torch.float32

    saving_checkpointer = TokenizerDistributedCheckpointer(
        _checkpoint_config(async_enabled=True),
        job,
        callbacks=None,
    )
    saving_checkpointer.save(
        reference_model,
        reference_optimizer,
        reference_scheduler,
        reference_scaler,
        iteration=3,
    )
    continuation_losses: list[torch.Tensor] = []
    for step in range(3, 6):
        continuation_losses.append(  # [] per entry
            _run_step(reference_ddp, reference_optimizer, reference_scheduler, inputs[step], targets[step])
        )
    final_model_state = copy.deepcopy(reference_model.state_dict())
    final_optimizer_state = copy.deepcopy(reference_optimizer.state_dict())
    final_scheduler_state = copy.deepcopy(reference_scheduler.state_dict())
    final_cpu_rng = torch.get_rng_state().clone()  # [R]
    final_cuda_rng = torch.cuda.get_rng_state(device).clone()  # [R]
    saving_checkpointer.finalize()
    dist.barrier()

    torch.manual_seed(9_100 + rank)
    resumed_model = _DropoutModel().to(device=device, dtype=torch.float32)
    resumed_optimizer = _build_fused_optimizer(resumed_model)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=2, gamma=0.8)
    resumed_scaler = torch.amp.GradScaler("cuda", enabled=False)
    assert resumed_optimizer.state_dict()["state"] == {}
    loading_checkpointer = TokenizerDistributedCheckpointer(
        _checkpoint_config(async_enabled=True),
        job,
        callbacks=None,
    )
    iteration = loading_checkpointer.load(
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
        resumed_scaler,
    )

    assert iteration == 3
    _assert_nested_exact(resumed_model.state_dict(), checkpoint_model_state)
    _assert_nested_exact(resumed_optimizer.state_dict(), checkpoint_optimizer_state)
    _assert_nested_exact(resumed_scheduler.state_dict(), checkpoint_scheduler_state)
    resumed_cpu_rng = torch.get_rng_state()  # [R]
    resumed_cuda_rng = torch.cuda.get_rng_state(device)  # [R]
    torch.testing.assert_close(resumed_cpu_rng, checkpoint_cpu_rng, rtol=0, atol=0)
    torch.testing.assert_close(resumed_cuda_rng, checkpoint_cuda_rng, rtol=0, atol=0)
    assert len(resumed_optimizer.state_dict()["state"]) == 4
    resumed_ddp = torch.nn.parallel.DistributedDataParallel(
        resumed_model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=True,
    )
    for offset, step in enumerate(range(3, 6)):
        resumed_loss = _run_step(  # []
            resumed_ddp,
            resumed_optimizer,
            resumed_scheduler,
            inputs[step],
            targets[step],
        )
        torch.testing.assert_close(resumed_loss, continuation_losses[offset], rtol=0, atol=0)

    _assert_nested_exact(resumed_model.state_dict(), final_model_state)
    _assert_nested_exact(resumed_optimizer.state_dict(), final_optimizer_state)
    _assert_nested_exact(resumed_scheduler.state_dict(), final_scheduler_state)
    resumed_final_cpu_rng = torch.get_rng_state()  # [R]
    resumed_final_cuda_rng = torch.cuda.get_rng_state(device)  # [R]
    torch.testing.assert_close(resumed_final_cpu_rng, final_cpu_rng, rtol=0, atol=0)
    torch.testing.assert_close(resumed_final_cuda_rng, final_cuda_rng, rtol=0, atol=0)
    loading_checkpointer.finalize()
    dist.barrier()


def test_four_rank_async_batched_muon_alternating_branch_resume_is_exact() -> None:
    """DCP resume must preserve the first alternating-task Batched Muon window exactly."""
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Run with torchrun --standalone --nproc-per-node=4 for the distributed resume gate.")
    artifact_root_env = os.environ.get("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT")
    if artifact_root_env is None:
        pytest.skip("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT must name a private shared test directory.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
    os.environ["IMAGINAIRE_OUTPUT_ROOT"] = str(Path(artifact_root_env).resolve())
    job = JobConfig(project="tokenizer_tests", group="dcp_optimizer", name="four_rank_batched_muon_alternating")

    torch.manual_seed(14_000 + rank)
    reference_model = _AlternatingBranchModel().to(device=device, dtype=torch.float32)
    reference_optimizer = _build_batched_muon_optimizer(reference_model)
    reference_scheduler = torch.optim.lr_scheduler.StepLR(reference_optimizer, step_size=2, gamma=0.8)
    reference_scaler = torch.amp.GradScaler("cuda", enabled=False)
    reference_ddp = torch.nn.parallel.DistributedDataParallel(
        reference_model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=True,
    )
    input_generator = torch.Generator().manual_seed(15_000 + rank)
    semantic_inputs = [
        torch.randn(8, 32, generator=input_generator).to(device=device, dtype=torch.float32) for _ in range(5)
    ]  # 5 x [B,32]
    semantic_targets = [
        torch.randn(8, 32, generator=input_generator).to(device=device, dtype=torch.float32) for _ in range(5)
    ]  # 5 x [B,32]
    reconstruction_inputs = [
        torch.randn(8, 32, generator=input_generator).to(device=device, dtype=torch.float32) for _ in range(5)
    ]  # 5 x [B,32]
    reconstruction_targets = [
        torch.randn(8, 32, generator=input_generator).to(device=device, dtype=torch.float32) for _ in range(5)
    ]  # 5 x [B,32]

    for step in range(3):
        _run_alternating_window(
            reference_ddp,
            reference_optimizer,
            reference_scheduler,
            semantic_inputs[step],
            semantic_targets[step],
            reconstruction_inputs[step],
            reconstruction_targets[step],
        )
    checkpoint_model_state = copy.deepcopy(reference_model.state_dict())
    checkpoint_optimizer_state = copy.deepcopy(reference_optimizer.state_dict())
    checkpoint_scheduler_state = copy.deepcopy(reference_scheduler.state_dict())

    saving_checkpointer = TokenizerDistributedCheckpointer(
        _checkpoint_config(async_enabled=True),
        job,
        callbacks=None,
    )
    saving_checkpointer.save(
        reference_model,
        reference_optimizer,
        reference_scheduler,
        reference_scaler,
        iteration=3,
    )
    continuation_losses = _run_alternating_window(
        reference_ddp,
        reference_optimizer,
        reference_scheduler,
        semantic_inputs[3],
        semantic_targets[3],
        reconstruction_inputs[3],
        reconstruction_targets[3],
    )
    final_model_state = copy.deepcopy(reference_model.state_dict())
    final_optimizer_state = copy.deepcopy(reference_optimizer.state_dict())
    final_scheduler_state = copy.deepcopy(reference_scheduler.state_dict())
    saving_checkpointer.finalize()
    dist.barrier()

    torch.manual_seed(16_000 + rank)
    resumed_model = _AlternatingBranchModel().to(device=device, dtype=torch.float32)
    resumed_optimizer = _build_batched_muon_optimizer(resumed_model)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=2, gamma=0.8)
    resumed_scaler = torch.amp.GradScaler("cuda", enabled=False)
    loading_checkpointer = TokenizerDistributedCheckpointer(
        _checkpoint_config(async_enabled=True),
        job,
        callbacks=None,
    )
    iteration = loading_checkpointer.load(
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
        resumed_scaler,
    )

    assert iteration == 3
    _assert_nested_exact(resumed_model.state_dict(), checkpoint_model_state)
    _assert_nested_exact(resumed_optimizer.state_dict(), checkpoint_optimizer_state)
    _assert_nested_exact(resumed_scheduler.state_dict(), checkpoint_scheduler_state)
    resumed_ddp = torch.nn.parallel.DistributedDataParallel(
        resumed_model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=True,
    )
    resumed_losses = _run_alternating_window(
        resumed_ddp,
        resumed_optimizer,
        resumed_scheduler,
        semantic_inputs[3],
        semantic_targets[3],
        reconstruction_inputs[3],
        reconstruction_targets[3],
    )

    for resumed_loss, reference_loss in zip(resumed_losses, continuation_losses, strict=True):
        torch.testing.assert_close(resumed_loss, reference_loss, rtol=0, atol=0)
    _assert_nested_exact(resumed_model.state_dict(), final_model_state)
    _assert_nested_exact(resumed_optimizer.state_dict(), final_optimizer_state)
    _assert_nested_exact(resumed_scheduler.state_dict(), final_scheduler_state)
    loading_checkpointer.finalize()
    dist.barrier()


def test_four_rank_fused_adam_rejects_non_adamw_mode() -> None:
    """Tokenizer DCP resume must reject the unqualified coupled-decay FusedAdam mode."""
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Run with torchrun --standalone --nproc-per-node=4 for the distributed resume gate.")
    artifact_root_env = os.environ.get("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT")
    if artifact_root_env is None:
        pytest.skip("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT must name a private shared test directory.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)

    model = _DropoutModel().to(device=device, dtype=torch.float32)
    optimizer = _build_fused_optimizer(model, adam_w_mode=False)
    initial_optimizer_state = copy.deepcopy(optimizer.state_dict())
    checkpoint_path = Path(artifact_root_env).resolve() / "unsupported_fused_adam" / "optim"
    if rank == 0:
        dcp.save(
            optimizer.state_dict(),
            storage_writer=FileSystemWriter(checkpoint_path),
            no_dist=True,
        )
    dist.barrier()

    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(optimizer, reader.read_metadata)
    with pytest.raises(ValueError, match="requires FusedAdam adam_w_mode == 1"):
        proxy.state_dict()
    _assert_nested_exact(optimizer.state_dict(), initial_optimizer_state)
    dist.barrier()


def test_four_rank_dedup_adamw_restores_cpu_step_tensor() -> None:
    """NCCL dedup transport must return non-capturable AdamW steps to CPU."""
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Run with torchrun --standalone --nproc-per-node=4 for the distributed resume gate.")
    artifact_root_env = os.environ.get("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT")
    if artifact_root_env is None:
        pytest.skip("TOKENIZER_DCP_OPTIMIZER_TEST_ROOT must name a private shared test directory.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
    os.environ["IMAGINAIRE_OUTPUT_ROOT"] = str(Path(artifact_root_env).resolve())
    job = JobConfig(project="tokenizer_tests", group="dcp_optimizer", name="four_rank_adamw")

    torch.manual_seed(12_000 + rank)
    reference_model = _DropoutModel().to(device=device, dtype=torch.float32)
    reference_ddp = torch.nn.parallel.DistributedDataParallel(
        reference_model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=True,
    )
    reference_optimizer = torch.optim.AdamW(
        [
            {
                "params": [*reference_model.input.parameters(), reference_model.unused],
                "lr": 1.0e-3,
                "name": "input",
            },
            {
                "params": list(reference_model.output.parameters()),
                "lr": 4.0e-4,
                "name": "output",
            },
        ],
        betas=(0.82, 0.94),
        foreach=False,
    )
    reference_scheduler = torch.optim.lr_scheduler.StepLR(reference_optimizer, step_size=2, gamma=0.75)
    reference_scaler = torch.amp.GradScaler("cuda", enabled=False)
    input_generator = torch.Generator().manual_seed(12_500 + rank)
    inputs = torch.randn(6, 7, generator=input_generator).to(device=device, dtype=torch.float32)  # [B,7]
    targets = torch.randn(6, 5, generator=input_generator).to(device=device, dtype=torch.float32)  # [B,5]
    _run_step(reference_ddp, reference_optimizer, reference_scheduler, inputs, targets)
    checkpoint_optimizer_state = copy.deepcopy(reference_optimizer.state_dict())
    assert len(checkpoint_optimizer_state["state"]) == 4
    for state in checkpoint_optimizer_state["state"].values():
        assert state["step"].device.type == "cpu"

    saving_checkpointer = TokenizerDistributedCheckpointer(
        _checkpoint_config(async_enabled=False),
        job,
        callbacks=None,
    )
    saving_checkpointer.save(
        reference_model,
        reference_optimizer,
        reference_scheduler,
        reference_scaler,
        iteration=1,
    )
    dist.barrier()

    resumed_model = _DropoutModel().to(device=device, dtype=torch.float32)
    resumed_optimizer = torch.optim.AdamW(
        [
            {
                "params": [*resumed_model.input.parameters(), resumed_model.unused],
                "lr": 1.0e-3,
                "name": "input",
            },
            {
                "params": list(resumed_model.output.parameters()),
                "lr": 4.0e-4,
                "name": "output",
            },
        ],
        betas=(0.82, 0.94),
        foreach=False,
    )
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=2, gamma=0.75)
    resumed_scaler = torch.amp.GradScaler("cuda", enabled=False)
    loading_checkpointer = TokenizerDistributedCheckpointer(
        _checkpoint_config(async_enabled=False),
        job,
        callbacks=None,
    )
    iteration = loading_checkpointer.load(
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
        resumed_scaler,
    )

    assert iteration == 1
    _assert_nested_exact(resumed_optimizer.state_dict(), checkpoint_optimizer_state)
    for state in resumed_optimizer.state_dict()["state"].values():
        assert state["step"].device.type == "cpu"
    dist.barrier()
    dist.destroy_process_group()

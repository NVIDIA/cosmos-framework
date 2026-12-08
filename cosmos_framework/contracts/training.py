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

"""Trainer, executor, optimization, and callback call-shape contracts."""

from collections.abc import Callable, ItemsView, Iterator
from typing import Any, NamedTuple, Protocol

import torch
from torch.distributed.device_mesh import DeviceMesh

from cosmos_framework.contracts.loss_statistics import LossStatistics

TrainingStepResult = tuple[dict[str, torch.Tensor], torch.Tensor]
TrainingClosure = Callable[[], TrainingStepResult]


class PhaseRoutingPort(Protocol):
    def get_optimizer_key(self, iteration: int) -> str: ...

    def get_phase(self, iteration: int) -> str: ...

    def zero_grad_for_phase(self, iteration: int) -> None: ...


class OptimizerBuilderPort(Protocol):
    def init_optimizer_scheduler(self, optimizer_config: Any, scheduler_config: Any) -> tuple[Any, Any]: ...


class UpdateHooksPort(Protocol):
    def on_train_start(self, memory_format: torch.memory_format = torch.preserve_format) -> None: ...

    def on_before_optimizer_step(self, optimizer: Any, scheduler: Any, iteration: int) -> None: ...

    def on_before_zero_grad(self, optimizer: Any, scheduler: Any, iteration: int) -> None: ...

    def on_after_backward(self, iteration: int = 0) -> None: ...


class ExecutorPort(OptimizerBuilderPort, UpdateHooksPort, Protocol):
    pipeline: torch.nn.Module
    config: Any

    def training_step(self, data_batch: dict[str, torch.Tensor], iteration: int) -> TrainingStepResult: ...

    def validation_step(self, data_batch: dict[str, torch.Tensor], iteration: int) -> TrainingStepResult: ...


class ClosureExecutorPort(Protocol):
    def training_step_closures(
        self,
        data_batch: dict[str, torch.Tensor],
        iteration: int,
    ) -> Iterator[tuple[str, TrainingClosure, bool]]: ...


class OptimizerContainerLike(Protocol):
    """Structural interface shared by i4 and release-mapped optimizer containers."""

    model: torch.nn.Module
    optimizers: list[torch.optim.Optimizer]

    def step(self) -> None: ...

    def zero_grad(self, set_to_none: bool = True) -> None: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state_dict: dict[str, Any]) -> None: ...


class PhaseOptimizerPort(Protocol):
    def step(self, key: str, grad_scaler: torch.amp.GradScaler) -> None: ...

    def zero_grad(self, key: str) -> None: ...

    def parameters_for_key(self, key: str) -> list[torch.nn.Parameter]: ...

    def get(self, key: str) -> torch.optim.Optimizer | OptimizerContainerLike | None: ...

    def items(self) -> ItemsView[str, torch.optim.Optimizer | OptimizerContainerLike]: ...


class PhaseSchedulerPort(Protocol):
    def step(self, key: str) -> None: ...

    def get(self, key: str) -> Any | None: ...

    def items(self) -> ItemsView[str, Any]: ...


class CallbackHooksPort(Protocol):
    def on_train_start(self, model: Any, iteration: int = 0) -> None: ...

    def on_training_step_start(self, model: Any, data: dict[str, torch.Tensor], iteration: int = 0) -> None: ...

    def on_training_step_batch_start(self, model: Any, data: dict[str, torch.Tensor], iteration: int = 0) -> None: ...

    def on_before_forward(self, iteration: int = 0) -> None: ...

    def on_after_forward(self, iteration: int = 0) -> None: ...

    def on_before_backward(self, model: Any, loss: torch.Tensor, iteration: int = 0) -> None: ...

    def on_after_backward(self, model: Any, iteration: int = 0) -> None: ...

    def on_before_dataloading(self, iteration: int = 0) -> None: ...

    def on_after_dataloading(self, iteration: int = 0) -> None: ...

    def on_optimizer_init_start(self) -> None: ...

    def on_optimizer_init_end(self) -> None: ...

    def on_before_optimizer_step(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None: ...

    def on_before_zero_grad(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        iteration: int = 0,
    ) -> None: ...

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None: ...

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None: ...

    def on_validation_start(self, model: Any, dataloader_val: Any, iteration: int = 0) -> None: ...

    def on_validation_step_start(self, model: Any, data: dict[str, torch.Tensor], iteration: int = 0) -> None: ...

    def on_validation_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None: ...

    def on_validation_end(self, model: Any, iteration: int = 0) -> None: ...

    def on_load_checkpoint_start(self, model: Any) -> None: ...

    def on_load_checkpoint_end(self, model: Any, iteration: int = 0, checkpoint_path: str | None = None) -> None: ...

    def on_load_checkpoint(self, model: Any, state_dict: dict[Any, Any]) -> None: ...

    def on_save_checkpoint_start(self, model: Any, iteration: int = 0) -> None: ...

    def on_save_checkpoint_end(self, model: Any, iteration: int = 0) -> None: ...

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None: ...

    def on_save_checkpoint(self, model: Any, state_dict: dict[Any, Any]) -> None: ...

    def on_train_end(self, model: Any, iteration: int = 0) -> None: ...

    def on_app_end(self) -> None: ...


class TrainerConfigView(Protocol):
    distributed_parallelism: str
    cp_input_direct_broadcast_min_bytes: int
    ddp: Any
    cudnn: Any
    seed: int
    grad_scaler_args: dict[str, Any]
    max_iter: int
    max_val_iter: int | None
    logging_iter: int
    run_validation: bool
    validation_iter: int
    run_validation_on_start: bool
    timeout_period: int
    memory_format: torch.memory_format
    grad_accum_iter: int
    straggler_detection: Any
    profiling: Any
    compile_config: Any
    save_zero_checkpoint: bool


# PyTorch CrossEntropyLoss treats targets equal to -100 as positions to
# exclude from the loss (its upstream default for ignore_index). Used
# wherever label tensors are assembled or CE losses are computed.
IGNORE_INDEX: int = -100


class Qwen35CaptionLoss(NamedTuple):
    """Scalar objective produced inside the FSDP root, before its weights reshard."""

    loss: torch.Tensor
    stats: LossStatistics


class HFModelConfigPort(Protocol):
    model_type: str


class HFModelParallelPort(Protocol):
    model: torch.nn.Module
    hf_config: HFModelConfigPort
    sound_und: bool


class Qwen35TextConfigPort(Protocol):
    pad_token_id: int | None


class Qwen35WarmupConfigPort(Protocol):
    model_type: str
    text_config: Qwen35TextConfigPort


class Qwen35WarmupModelPort(Protocol):
    hf_config: Qwen35WarmupConfigPort
    training: bool

    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]: ...

    def train(self, mode: bool = True) -> "Qwen35WarmupModelPort": ...

    def zero_grad(self, set_to_none: bool = True) -> None: ...

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
    ) -> torch.Tensor | Qwen35CaptionLoss: ...


class AuxLossFreeControllerConfigPort(Protocol):
    @property
    def enabled(self) -> bool: ...

    @property
    def update_speed(self) -> float: ...

    @property
    def max_bias(self) -> float | None: ...


class RouterBiasStatePort(Protocol):
    input_centering: str
    ema_momentum: float
    router_bias: torch.Tensor
    router_bias_sum: torch.Tensor
    router_bias_count: torch.Tensor


class GenerationMoEControllerStatePort(Protocol):
    @property
    def aux_loss_free_load_balancing_config(self) -> AuxLossFreeControllerConfigPort: ...

    @property
    def cosine_router(self) -> RouterBiasStatePort: ...

    expert_bias: torch.Tensor
    tokens_per_expert: torch.Tensor




class MoEUpdateCallbackPort(Protocol):
    def __call__(self, net: torch.nn.Module, device_mesh: DeviceMesh | None = None) -> None: ...


class MoESyncCallbackPort(Protocol):
    def __call__(self, net: torch.nn.Module, net_ema: torch.nn.Module) -> None: ...


class LLMEmaConfigPort(Protocol):
    @property
    def enabled(self) -> bool: ...

    @property
    def decay_type(self) -> str: ...

    @property
    def fixed_decay(self) -> float: ...

    @property
    def rate(self) -> float: ...

    @property
    def iteration_shift(self) -> int: ...


class LLMEmaOwnerConfigPort(Protocol):
    @property
    def ema(self) -> LLMEmaConfigPort: ...


class LLMEmaWorkerPort(Protocol):
    def copy_to(self, src_model: torch.nn.Module, tgt_model: torch.nn.Module) -> None: ...

    def update_average(self, src_model: torch.nn.Module, tgt_model: torch.nn.Module, beta: float = 0.9999) -> None: ...

    def cache(self, parameters: Iterator[torch.nn.Parameter], is_cpu: bool = False) -> None: ...

    def restore(self, parameters: Iterator[torch.nn.Parameter]) -> None: ...


class LLMEmaStatePort(Protocol):
    @property
    def config(self) -> LLMEmaOwnerConfigPort: ...

    @property
    def net(self) -> torch.nn.Module: ...

    @property
    def net_ema(self) -> torch.nn.Module: ...

    @property
    def net_ema_worker(self) -> LLMEmaWorkerPort: ...

    ema_exp_coefficient: float | None

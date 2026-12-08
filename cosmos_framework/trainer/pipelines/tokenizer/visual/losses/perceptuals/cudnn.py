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

"""cuDNN execution controls for frozen perceptual losses."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch


@contextmanager
def _temporary_cudnn_benchmark(enabled: bool) -> Iterator[None]:
    """Temporarily select cuDNN convolution benchmarking and restore it on exit."""
    previous = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = enabled
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = previous


class _FrozenLossCudnnBenchmarkFunction(torch.autograd.Function):
    """Keep a cuDNN benchmark override active for a frozen loss's backward graph."""

    @staticmethod
    def forward(
        ctx: Any,
        input_tensor: torch.Tensor,  # [B,C,H,W]
        target_tensor: torch.Tensor,  # [B,C,H,W]
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        cudnn_benchmark: bool,
    ) -> torch.Tensor:  # returns: [B,...]
        input_requires_grad = bool(ctx.needs_input_grad[0])
        target_requires_grad = bool(ctx.needs_input_grad[1])
        with torch.enable_grad(), _temporary_cudnn_benchmark(cudnn_benchmark):
            inner_input = input_tensor.detach().requires_grad_(input_requires_grad)  # [B,C,H,W]
            inner_target = target_tensor.detach().requires_grad_(target_requires_grad)  # [B,C,H,W]
            inner_output = loss_fn(inner_input, inner_target)  # [B,...]

        ctx.inner_graph = (inner_input, inner_target, inner_output)
        ctx.cudnn_benchmark = cudnn_benchmark
        return inner_output.detach()  # [B,...]

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,  # [B,...]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        inner_input, inner_target, inner_output = ctx.inner_graph
        differentiable_inputs = [
            tensor for tensor in (inner_input, inner_target) if tensor.requires_grad
        ]  # list[[B,C,H,W]]
        with torch.enable_grad(), _temporary_cudnn_benchmark(ctx.cudnn_benchmark):
            gradients = torch.autograd.grad(
                inner_output,
                differentiable_inputs,
                grad_output,
                allow_unused=True,
            )  # tuple[[B,C,H,W] | None,...]

        gradient_iterator = iter(gradients)
        input_gradient = next(gradient_iterator) if inner_input.requires_grad else None  # [B,C,H,W] | None
        target_gradient = next(gradient_iterator) if inner_target.requires_grad else None  # [B,C,H,W] | None
        del ctx.inner_graph
        return input_gradient, target_gradient, None, None


def run_frozen_loss_with_cudnn_benchmark(
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    input_tensor: torch.Tensor,  # [B,C,H,W]
    target_tensor: torch.Tensor,  # [B,C,H,W]
    *,
    cudnn_benchmark: bool | None,
) -> torch.Tensor:  # returns: [B,...]
    """Run a frozen two-input loss with an optional loss-local cuDNN policy.

    A plain context manager covers only convolution forwards because the outer
    training backward runs after the loss returns. The custom autograd boundary
    retains the frozen inner graph and re-enters the same policy while computing
    input gradients, without changing cuDNN behavior for the tokenizer model.
    """
    if cudnn_benchmark is None:
        return loss_fn(input_tensor, target_tensor)  # [B,...]

    if not torch.is_grad_enabled() or not (input_tensor.requires_grad or target_tensor.requires_grad):
        with _temporary_cudnn_benchmark(cudnn_benchmark):
            return loss_fn(input_tensor, target_tensor)  # [B,...]

    return _FrozenLossCudnnBenchmarkFunction.apply(  # [B,...]
        input_tensor,
        target_tensor,
        loss_fn,
        cudnn_benchmark,
    )


__all__ = ["run_frozen_loss_with_cudnn_benchmark"]

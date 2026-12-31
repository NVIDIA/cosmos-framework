# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""BackwardSpanTimer reads the stream time between its gradient marks, with MethodTimer's lifecycle."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cosmos_framework.runtime.profiling.method_timer import BackwardSpanTimer, GradMark, MethodTimer

pytestmark = [
    pytest.mark.L0,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA events need a GPU"),
]

# GPU cycles of injected backward work; about 10-20 ms on current GPUs.
_SLEEP_CYCLES = 20_000_000


class _SleepInBackward(torch.autograd.Function):
    """Identity whose backward keeps the stream busy for a fixed number of cycles."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.clone()

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        torch.cuda._sleep(_SLEEP_CYCLES)
        return grad


class _Stage(nn.Module):
    """A stage whose backward is the injected sleep, with a frozen-input variant for the missing-end case."""

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # [N,D] -> [N,D]
        return _SleepInBackward.apply(hidden)


def _sleep_ms() -> float:
    """Measured stream time of one injected sleep on this GPU."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(_SLEEP_CYCLES)
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def _input() -> torch.Tensor:
    return torch.randn(8, 4, device="cuda", requires_grad=True)  # [N,D]


def _timed_backward(timer: BackwardSpanTimer, loss: torch.Tensor) -> None:
    timer.backward_begin()
    loss.backward()
    timer.backward_finish()


def test_the_span_runs_from_the_output_mark_to_the_input_mark() -> None:
    stage = _Stage()
    timer = BackwardSpanTimer([GradMark(stage, "forward")], [GradMark(stage, "forward", 0)])
    reference = _sleep_ms()
    timer.reset()
    _timed_backward(timer, stage(_input()).sum())
    elapsed = timer.stop_and_read_ms()
    assert 0.8 * reference < elapsed < 1.5 * reference + 2.0
    timer.restore()


def test_a_keyword_argument_can_end_the_span() -> None:
    class _KeywordStage(nn.Module):
        def forward(self, *, hidden: torch.Tensor) -> torch.Tensor:
            return _SleepInBackward.apply(hidden)

    stage = _KeywordStage()
    timer = BackwardSpanTimer([GradMark(stage, "forward")], [GradMark(stage, "forward", "hidden")])
    reference = _sleep_ms()
    timer.reset()
    _timed_backward(timer, stage(hidden=_input()).sum())
    assert 0.8 * reference < timer.stop_and_read_ms() < 1.5 * reference + 2.0
    timer.restore()


def test_a_span_whose_end_is_never_reached_ends_with_the_backward_call() -> None:
    """A frozen first layer: the gradient never reaches the end mark, so the span ends where backward ends."""
    stage = _Stage()
    frozen = nn.Linear(4, 4, device="cuda").requires_grad_(False)
    timer = BackwardSpanTimer([GradMark(stage, "forward")], [GradMark(frozen, "forward")])
    reference = _sleep_ms()
    timer.reset()
    hidden = frozen(torch.randn(8, 4, device="cuda")).requires_grad_(True)
    _timed_backward(timer, stage(hidden).sum())
    assert 0.8 * reference < timer.stop_and_read_ms() < 1.5 * reference + 2.0
    timer.restore()


def test_gradient_accumulation_sums_the_backward_calls() -> None:
    stage = _Stage()
    timer = BackwardSpanTimer([GradMark(stage, "forward")], [GradMark(stage, "forward", 0)])
    reference = _sleep_ms()
    timer.reset()
    for _ in range(2):
        _timed_backward(timer, stage(_input()).sum())
    assert 1.6 * reference < timer.stop_and_read_ms() < 3.0 * reference + 4.0
    timer.restore()


def test_no_marks_are_placed_off_the_timed_path() -> None:
    stage = _Stage()
    timer = BackwardSpanTimer([GradMark(stage, "forward")], [GradMark(stage, "forward", 0)])
    output = stage(_input())  # never reset(): not timing
    assert type(output.grad_fn).__name__ == "_SleepInBackwardBackward"
    timer.reset()
    output = stage(_input())
    assert type(output.grad_fn).__name__ == "_GradMarkerBackward"
    assert timer.stop_and_read_ms() == 0.0, "no backward ran, so there is no span"
    output = stage(_input())  # stopped again
    assert type(output.grad_fn).__name__ == "_SleepInBackwardBackward"
    timer.restore()


def test_an_activation_checkpoint_recompute_places_no_extra_marks() -> None:
    stage = _Stage()
    timer = BackwardSpanTimer([GradMark(stage, "forward")], [GradMark(stage, "forward", 0)])
    timer.reset()
    output = checkpoint(stage, _input(), use_reentrant=False)
    timer.backward_begin()
    output.sum().backward()
    timer.backward_finish()
    ((_, _, starts, ends),) = timer._calls
    assert (len(starts), len(ends)) == (1, 1), "the recompute in backward must not mark again"
    timer.stop_and_read_ms()
    timer.restore()


def test_timers_on_one_method_restore_it_newest_first() -> None:
    stage = _Stage()
    original = stage.forward
    forward_timer = MethodTimer(stage, "forward")
    backward_timer = BackwardSpanTimer([GradMark(stage, "forward")], [GradMark(stage, "forward", 0)])
    backward_timer.restore()
    forward_timer.restore()
    assert stage.forward == original
    assert "forward" not in vars(stage) or vars(stage)["forward"] == original

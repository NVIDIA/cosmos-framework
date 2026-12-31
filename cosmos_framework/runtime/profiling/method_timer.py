# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


class MethodTimer:
    """Splits one method's time out of a step's wall clock, without perturbing it.

    Monkeypatches ``getattr(model, method_name)`` to bracket each call with a pair of
    ``torch.cuda.Event``. Recording an event is a stream marker, not a synchronize -- it
    costs a small host-side enqueue and nothing on the GPU side, so it does not serialize
    work or change what overlaps with what. ``Event.elapsed_time`` itself blocks the CPU
    until both of its events have completed (the CUDA runtime's own behavior for
    ``cudaEventElapsedTime``, not something this class adds), so ``stop_and_read_ms`` never
    needs a ``torch.cuda.synchronize()`` call of its own beforehand.

    Off the timed path (``reset()`` not called since the last ``stop_and_read_ms()``), calls
    pass straight through with no event recording at all -- e.g. warm-up steps in the
    ``cost_model`` benchmark, or the ``hit_thres`` warm-up window in ``IterSpeed``.

    Generic over which method it brackets, so one class serves every monkeypatched timing
    site: the offline ``cost_model.benchmark`` calibration script times ``model.encode``
    with it, and live in production training ``callbacks.iter_speed.IterSpeed`` installs one
    per method it wants a per-step time series for (``encode``, ``_prepare_training_data``).
    """

    def __init__(self, model: Any, method_name: str) -> None:
        self._model = model
        self._method_name = method_name
        self._original = getattr(model, method_name)
        self._pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._active = False
        setattr(model, method_name, self._timed_call)

    def _timed_call(self, *args: Any, **kwargs: Any) -> Any:
        if not self._active:
            return self._original(*args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = self._original(*args, **kwargs)
        end.record()
        self._pairs.append((start, end))
        return result

    def reset(self) -> None:
        """Start a new timed window: drop any prior pairs and begin recording."""
        self._pairs = []
        self._active = True

    def stop_and_read_ms(self) -> float:
        """Stop recording and return total time (ms) across every call since ``reset()``.

        Blocks the CPU on the completion of every recorded pair -- see the class docstring --
        so the caller does not need to synchronize first.
        """
        self._active = False
        return sum(start.elapsed_time(end) for start, end in self._pairs)

    def restore(self) -> None:
        """Undo the monkeypatch, restoring the model's own method."""
        setattr(self._model, self._method_name, self._original)


@dataclass(frozen=True)
class GradMark:
    """Where a ``BackwardSpanTimer`` marks the gradient: on the primary tensor a method returns
    (``argument=None``), or on one of its arguments (a keyword name, or a positional index).

    The primary tensor of a return value is the tensor itself, its ``last_hidden_state`` or its
    first element. A mark on a tensor that does not require grad is skipped.
    """

    owner: Any
    method_name: str
    argument: str | int | None = None


def _in_backward() -> bool:
    """Whether autograd is running a backward on this thread, e.g. an activation-checkpoint recompute."""
    return torch._C._current_graph_task_id() != -1


class _GradMarker(torch.autograd.Function):
    """Identity in the forward; calls ``on_grad`` when the gradient passes back through."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, on_grad: Callable[[], None]) -> torch.Tensor:
        ctx.on_grad = on_grad
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        ctx.on_grad()
        return grad, None


def _map_primary_tensor(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Apply ``fn`` to a return value's primary tensor (see ``GradMark``); other values pass through."""
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(getattr(value, "last_hidden_state", None), torch.Tensor):
        value.last_hidden_state = fn(value.last_hidden_state)
        return value
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
        return type(value)([fn(value[0]), *value[1:]])
    return value


class BackwardSpanTimer:
    """Splits one backward span out of a step's wall clock: ``MethodTimer``'s sibling for the backward.

    A backward has no method call to bracket, so the span is bounded by gradient marks instead: the
    span starts when the gradient reaches a ``start`` mark and ends when it reaches an ``end`` mark.
    Each mark monkeypatches ``getattr(mark.owner, mark.method_name)`` to pass the marked tensor
    through an identity autograd function, whose backward records a ``torch.cuda.Event`` -- a stream
    marker, as in ``MethodTimer``, so it does not change what overlaps with what. A reading is the
    stream time between the marks: the span's kernels and any time the stream waits inside it.

    The trainer's backward call bounds the marks: ``backward_begin()`` and ``backward_finish()``
    bracket each ``loss.backward()``. Within one backward call the span runs from the earliest start
    mark to the latest end mark; if a start mark fired but no end mark did (the marked tensor's
    producer is frozen, so the gradient never reaches it), the span ends where the backward call
    ends. With gradient accumulation the backward calls' spans are summed.

    Marks are placed only while timing (between ``reset()`` and ``stop_and_read_ms()``), with grad
    enabled, outside a backward pass (so an activation-checkpoint recompute adds no marks) and
    outside ``torch.compile`` tracing; off the timed path calls pass straight through.
    """

    def __init__(self, start: list[GradMark], end: list[GradMark]) -> None:
        if not start:
            raise ValueError("A backward span needs at least one start mark")
        self._patches: list[tuple[Any, str, Any]] = []
        self._active = False
        # One entry per backward call: [begin, finish or None, start events, end events].
        self._calls: list[list[Any]] = []
        for mark in start:
            self._patch(mark, "start")
        for mark in end:
            self._patch(mark, "end")

    def _patch(self, mark: GradMark, kind: str) -> None:
        original = getattr(mark.owner, mark.method_name)

        def place(tensor: torch.Tensor) -> torch.Tensor:
            if not (self._active and tensor.requires_grad and torch.is_grad_enabled()):
                return tensor
            if _in_backward() or torch.compiler.is_compiling():
                return tensor
            return _GradMarker.apply(tensor, lambda: self._on_grad(kind))

        def marked_call(*args: Any, **kwargs: Any) -> Any:
            if mark.argument is None:
                return _map_primary_tensor(original(*args, **kwargs), place)
            if isinstance(mark.argument, str):
                if isinstance(kwargs.get(mark.argument), torch.Tensor):
                    kwargs = {**kwargs, mark.argument: place(kwargs[mark.argument])}
            elif mark.argument < len(args) and isinstance(args[mark.argument], torch.Tensor):
                args = (*args[: mark.argument], place(args[mark.argument]), *args[mark.argument + 1 :])
            return original(*args, **kwargs)

        setattr(mark.owner, mark.method_name, marked_call)
        self._patches.append((mark.owner, mark.method_name, original))

    def _on_grad(self, kind: str) -> None:
        if not self._active or not self._calls or self._calls[-1][1] is not None:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._calls[-1][2 if kind == "start" else 3].append(event)

    def backward_begin(self) -> None:
        """Mark the start of a backward call (the reference the span is measured from)."""
        if self._active:
            begin = torch.cuda.Event(enable_timing=True)
            begin.record()
            self._calls.append([begin, None, [], []])

    def backward_finish(self) -> None:
        """Mark the end of the current backward call."""
        if self._active and self._calls and self._calls[-1][1] is None:
            finish = torch.cuda.Event(enable_timing=True)
            finish.record()
            self._calls[-1][1] = finish

    def reset(self) -> None:
        """Start a new timed window: drop any prior events and begin marking."""
        self._calls = []
        self._active = True

    def stop_and_read_ms(self) -> float:
        """Stop marking and return the span's total time (ms) across every backward call since ``reset()``.

        Waits for the last event it recorded before reading: ``Event.elapsed_time`` raises rather than
        waits for an event that has not completed. In training that event has normally completed
        already (the step's loss or gradient-norm reads synchronize the device), so the wait is free.
        """
        self._active = False
        last = self._last_event()
        if last is not None:
            last.synchronize()
        total = 0.0
        for begin, finish, starts, ends in self._calls:
            if not starts:
                continue
            first = min(begin.elapsed_time(event) for event in starts)
            if ends:
                last = max(begin.elapsed_time(event) for event in ends)
            elif finish is not None:
                last = begin.elapsed_time(finish)
            else:
                continue
            total += max(0.0, last - first)
        self._calls = []
        return total

    def _last_event(self) -> torch.cuda.Event | None:
        """The newest event recorded since ``reset()``: the last call's finish, else its newest mark, else its begin."""
        if not self._calls:
            return None
        begin, finish, starts, ends = self._calls[-1]
        if finish is not None:
            return finish
        marks = starts + ends
        return marks[-1] if marks else begin

    def restore(self) -> None:
        """Undo every monkeypatch, newest first, restoring each method this timer replaced."""
        for owner, method_name, original in reversed(self._patches):
            setattr(owner, method_name, original)
        self._patches = []

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Thin torch.distributed helpers so the ENTRIES never touch dist primitives directly.

The entry loop runs symmetrically on every torchrun rank, but a handful of things are
per-JOB global state (process-group lifecycle, single-decision values like the run
timestamp, world sizing). Those live here; the entry stays pure orchestration. Imports
of torch are function-local so this module stays importable on login nodes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, NoReturn, TypeVar, cast, overload

if TYPE_CHECKING:
    import torch
    from torch.distributed import ProcessGroup

_Result = TypeVar("_Result")
_MISSING = object()


def init_local_process_group() -> None:
    """Join torchrun's NCCL world (the FSDP mesh) and pin this rank's device. Safe to
    call when the group already exists."""
    import os

    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))


def destroy_process_group_if_initialized() -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


def world_size_or_1() -> int:
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_initialized() else 1


def rank_or_0() -> int:
    """This rank in the default process group, or 0 outside one (the single-process case)."""
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


def collective_device(group: ProcessGroup | None = None) -> torch.device:
    """Return a device compatible with the selected process group's backend.

    Callers must first establish that the default process group is initialized.
    """
    import torch
    import torch.distributed as dist

    backend = str(dist.get_backend() if group is None else dist.get_backend(group)).lower()
    if "nccl" in backend:
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def rank_mean_count(local_count: float, device: torch.device) -> float:
    """Average the local count (including fractional episode weights), or return it unchanged on one rank."""
    import torch
    import torch.distributed as dist

    local = float(local_count)
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return local
    count = torch.tensor([local], device=device)  # [1]
    dist.all_reduce(count, op=dist.ReduceOp.AVG)
    return float(count.item())


def rank_max_count(local_count: int, device: torch.device) -> int:
    """Return the maximum count across ranks, or the local count outside a process group."""
    import torch
    import torch.distributed as dist

    local = int(local_count)
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return local
    count = torch.tensor([local], dtype=torch.int64, device=device)  # [1]
    dist.all_reduce(count, op=dist.ReduceOp.MAX)
    return int(count.item())


def rank_sum_count(local_count: int, device: torch.device) -> int:
    """Return the summed count across ranks, or the local count outside a process group."""
    import torch
    import torch.distributed as dist

    local = int(local_count)
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return local
    count = torch.tensor([local], dtype=torch.int64, device=device)  # [1]
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    return int(count.item())


def rank_any(local: bool) -> bool:
    """Return whether ANY rank passed True, or `local` outside a process group.

    The boolean case of `rank_max_count`, given its own name because that is what the callers mean
    and because it can pick the device itself -- a caller reducing a flag has no reason to know which
    device the backend wants.

    Use this when a verdict is VACUOUS on some ranks and must not be allowed to decide for the ranks
    where it is not. The motivating case: `select_chunk` round-robins, so a rank legitimately gets an
    empty chunk when the batch is smaller than the mesh, and a rank that compared nothing must not
    retire a guard on behalf of ranks that hold data. `any` is the correct quantifier there; `all`
    would let one empty rank veto, and a rank-local decision would let it certify.

    Args:
        local: this rank's verdict.

    Returns:
        True iff at least one rank passed True.
    """
    import torch
    import torch.distributed as dist

    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return bool(local)
    flag = torch.tensor([1 if local else 0], dtype=torch.int64, device=collective_device())  # [1]
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(int(flag.item()))


def context_parallel_groups(gathered: Sequence[_Result], context_parallel: int, context: str) -> list[_Result]:
    """Keep one entry per context-parallel group from a rank-ordered all-gather.

    A CP group is ``context_parallel`` adjacent ranks that hold the same samples, so each of its
    members must report the same value and the group contributes it once. ``context_parallel=1``
    returns every entry.
    """
    if type(context_parallel) is not int or context_parallel < 1 or len(gathered) % context_parallel:
        raise ValueError(
            f"{context}: {len(gathered)} gathered ranks do not form context-parallel groups of {context_parallel!r}"
        )
    groups = [list(gathered[start : start + context_parallel]) for start in range(0, len(gathered), context_parallel)]
    for index, members in enumerate(groups):
        # Members can be whole shards of episodes, so name the disagreeing ranks rather than print them.
        disagreeing = [
            index * context_parallel + offset for offset, member in enumerate(members) if member != members[0]
        ]
        if disagreeing:
            raise RuntimeError(
                f"{context} differs inside context-parallel group {index}: ranks {disagreeing} disagree with "
                f"rank {index * context_parallel}"
            )
    return [members[0] for members in groups]


def rank_identical(value: _Result, context: str) -> _Result:
    """Return one value after every default-process-group rank proves equality."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return value
    values: list[_Result | None] = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    first = values[0]
    if any(candidate != first for candidate in values[1:]):
        raise RuntimeError(f"{context} differs across ranks: {values!r}")
    return cast(_Result, first)


def is_dtensor_sharded(module: torch.nn.Module) -> bool:
    """Return whether any parameter or its storage is a DTensor shard."""
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    return any(
        isinstance(parameter, DTensor) or isinstance(getattr(parameter, "data", None), DTensor)
        for parameter in module.parameters()
    )


@overload
def raise_if_any_rank_failed(local_error: None, context: str, *, group: ProcessGroup | None = None) -> None: ...


@overload
def raise_if_any_rank_failed(
    local_error: BaseException | str, context: str, *, group: ProcessGroup | None = None
) -> NoReturn: ...


def raise_if_any_rank_failed(
    local_error: BaseException | str | None, context: str, *, group: ProcessGroup | None = None
) -> None:
    """Converge recoverable local failures before a later collective phase."""
    import torch
    import torch.distributed as dist

    options = {"group": group} if group is not None else {}
    if not dist.is_initialized() or dist.get_world_size(**options) == 1:
        if local_error is not None:
            if isinstance(local_error, BaseException):
                raise local_error
            raise RuntimeError(f"{context} failed: {local_error}")
        return
    error_text = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    failed = torch.tensor(error_text is not None, dtype=torch.int32, device=collective_device(**options))  # []
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, **options)
    if not bool(failed.item()):
        return
    _raise_rank_errors(error_text, context, group=group)


def _raise_rank_errors(error_text: str | None, context: str, *, group: ProcessGroup | None = None) -> NoReturn:
    import torch.distributed as dist

    options = {"group": group} if group is not None else {}
    errors: list[str | None] = [None] * dist.get_world_size(**options)
    dist.all_gather_object(errors, error_text, **options)
    details = "; ".join(f"rank {rank}: {error}" for rank, error in enumerate(errors) if error is not None)
    raise RuntimeError(f"{context} failed on one or more ranks: {details}")


@contextmanager
def converge_input_preparation(has_input: bool, *, context: str, empty_message: str) -> Iterator[None]:
    """Converge rank-local checks and global batch presence in one vote."""
    import torch
    import torch.distributed as dist

    error: BaseException | None = None
    try:
        yield
    except BaseException as exc:  # noqa: BLE001 -- all ranks must reach the vote
        error = exc
    failed = error is not None
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if distributed:
        flags = torch.tensor([has_input, failed], dtype=torch.int32, device=collective_device())  # [2]
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        has_input, failed = flags.tolist()
    if not has_input:
        raise ValueError(empty_message)
    if failed and distributed:
        _raise_rank_errors(None if error is None else f"{type(error).__name__}: {error}", context)
    if error is not None:
        raise error


def run_rank_converged(
    action: Callable[[], _Result],
    context: str,
    *,
    raise_errors: Callable[[BaseException | str | None, str], None] | None = None,
) -> _Result:
    """Run local preparation and return only after every rank reports success."""
    result: _Result | object = _MISSING
    error: BaseException | None = None
    try:
        result = action()
    except BaseException as caught:  # noqa: BLE001 -- peers must not enter a later collective alone
        error = caught
    (raise_errors or raise_if_any_rank_failed)(error, context)
    if result is _MISSING:
        raise RuntimeError(f"{context} completed without a result")
    return cast(_Result, result)


def broadcast_from_rank0(
    value_fn: Callable[[], _Result],
    *,
    context: str = "rank-zero value preparation",
) -> _Result:
    """Evaluate `value_fn()` on rank 0 ONLY and broadcast the result (single-decision
    values, e.g. a freshly minted run timestamp — ranks must not compute it
    independently). Outside a process group: just evaluate locally."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return value_fn()
    value: _Result | None = None

    def prepare() -> None:
        nonlocal value
        if dist.get_rank() == 0:
            value = value_fn()

    run_rank_converged(prepare, context)
    holder: list[_Result | None] = [value]
    dist.broadcast_object_list(holder, src=0)
    return cast(_Result, holder[0])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Checkpoint work coordination with one async slot per participating rank."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

# The next save/finalize joins this slot. Background exceptions must be carried explicitly because
# Python threads otherwise only print them and training could continue after losing a checkpoint.
_write_thread: threading.Thread | None = None
_write_error: BaseException | None = None
_JOIN_POLL_SECONDS = 0.25
_peers_done = threading.Event()


def remote_writers_finished() -> bool:
    """Whether the drain has confirmed that no nonzero rank can still send a receipt."""
    return _peers_done.is_set()


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


def run_rank0_converged(action: Callable[[], None], context: str) -> None:
    """Run one rank-zero action and propagate every failure to all ranks."""
    error: BaseException | None = None
    if _rank() == 0:
        try:
            action()
        except BaseException as caught:  # noqa: BLE001 -- every rank must exit together
            error = caught
    from cosmos_framework.posttrain.utils.dist import raise_if_any_rank_failed

    raise_if_any_rank_failed(error, context)


def join_pending_rank0() -> None:
    """Join only this process's slot. Distributed callers must use `wait_for_pending`."""
    global _write_error, _write_thread

    if _write_thread is not None:
        _write_thread.join()
        _write_thread = None
    if _write_error is not None:
        error, _write_error = _write_error, None
        raise RuntimeError(f"async checkpoint write failed: {error}") from error


def _background_write(target: Callable[..., None], args: tuple[Any, ...]) -> None:
    """Run one background job and retain its exception for the next join."""
    global _write_error

    try:
        target(*args)
    except BaseException as error:  # noqa: BLE001 -- join_pending_rank0 re-raises it
        _write_error = error


def start_background_write(
    target: Callable[..., None],
    args: tuple[Any, ...],
    *,
    context: str,
    active: bool | None = None,
) -> None:
    """Start workers on selected ranks (default rank zero) only after every launch succeeds."""
    global _write_thread

    from cosmos_framework.posttrain.utils.dist import raise_if_any_rank_failed

    # A leader must not upload or wait for receipts until all its peers have a live thread.
    ready = threading.Event()
    proceed = False

    def run_when_ready() -> None:
        ready.wait()
        if proceed:
            _background_write(target, args)

    launch_error: BaseException | None = None
    started: threading.Thread | None = None
    if active is None:
        active = _rank() == 0
    if _write_thread is not None:
        launch_error = RuntimeError("previous checkpoint worker has not been joined")
    elif active:
        try:
            thread = threading.Thread(target=run_when_ready, daemon=False)
            thread.start()
            # Publish the slot only after a successful start; finalize must never join an unstarted thread.
            started = thread
        except BaseException as error:  # noqa: BLE001 -- every rank must exit together
            launch_error = error

    try:
        raise_if_any_rank_failed(launch_error, context)
        _write_thread = started
        _peers_done.clear()
        proceed = True
    finally:
        ready.set()
        if started is not None and not proceed:
            started.join()


def wait_for_pending(context: str = "checkpoint finalization") -> None:
    """Drain every async slot without leaving peers inside one collective for the entire upload."""
    from cosmos_framework.posttrain.utils.dist import (
        collective_device,
        rank_max_count,
        run_rank_converged,
        world_size_or_1,
    )

    # Only main threads vote. Sleep on all ranks so an idle peer never spins inside NCCL
    # while another rank waits on an upload that can outlast the process-group timeout.
    if world_size_or_1() > 1:
        # Remote workers report before exiting. Once only the coordinator remains, it can
        # distinguish a lost store acknowledgement from a slow upload without a fixed deadline.
        coordinator, remote = 1, 2
        active = coordinator if _rank() == 0 else remote
        device = collective_device()
        while True:
            running = _write_thread is not None and _write_thread.is_alive()
            state = rank_max_count(active if running else 0, device)
            if not state:
                break
            if state == coordinator:
                _peers_done.set()
            time.sleep(_JOIN_POLL_SECONDS)
    run_rank_converged(join_pending_rank0, context)

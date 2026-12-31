# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Read the first policy pack's routing pieces on four CPU threads, inside its RPC."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import numpy as np
    import torch
    from numpy.typing import NDArray

_ACTIVE: ContextVar[ThreadPoolExecutor | None] = ContextVar("first_policy_route_reads", default=None)
_WORKERS = 4
_COUNTS: ContextVar[dict[str, int] | None] = ContextVar("first_route_counts", default=None)
_EXPECTED: ContextVar[tuple[int, int] | None] = ContextVar("first_policy_route_shape", default=None)


@contextmanager
def first_pack(expected: tuple[int, int] | None = None, counts: dict[str, int] | None = None) -> Iterator[None]:
    """The calling thread alone can dispatch pieces. No state survives the first load."""
    if _ACTIVE.get() is not None:
        raise RuntimeError("Nested first policy pack")
    with ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="first-route") as pool:
        token = _ACTIVE.set(pool)
        shape_token = _EXPECTED.set(expected)
        count_token = _COUNTS.set(counts)
        try:
            yield
        finally:
            _COUNTS.reset(count_token)
            _EXPECTED.reset(shape_token)
            _ACTIVE.reset(token)


def _view(data: bytes, rows: int, expected: tuple[int, int] | None = None) -> NDArray[np.uint16] | None:
    """Use NumPy's header reader and its normal header-size limit on the verified bytes."""
    import numpy as np

    try:
        with io.BytesIO(data) as stream:
            if np.lib.format.read_magic(stream) != (1, 0):
                return None
            shape, fort, dtype = np.lib.format.read_array_header_1_0(stream)
            offset = stream.tell()
    except (ValueError, EOFError, TypeError, UnicodeError, OverflowError, SyntaxError):
        return None
    # Reject everything outside this single safe format. The original reader
    # handles all other formats and errors with allow_pickle=False.
    if (
        fort
        or len(shape) != 3
        or any(type(d) is not int or d <= 0 for d in shape)
        or shape[0] != rows
        or (expected is not None and shape[1:] != expected)
        or dtype.hasobject
        or dtype != np.dtype("<u2")
        or not dtype.isnative
        or len(data) != offset + rows * shape[1] * shape[2] * dtype.itemsize
    ):
        return None
    return np.frombuffer(data, dtype=dtype, offset=offset).reshape(shape)


def read_first(
    directory: Path,
    recorded: Mapping[str, Any],
    length: int,
    read_verified: Callable[[Path, Mapping[str, Any]], bytes],
) -> torch.Tensor | None:
    """Return None before handing a non-specialized segment back to the original loader."""
    active = _ACTIVE.get()
    if active is None:
        return None
    import numpy as np
    import torch

    counters = _COUNTS.get()
    if counters is not None:
        counters["attempts"] += 1
    pool = active
    pieces = recorded.get("routing") or []
    end = 0
    tasks: list[tuple[int, int, Mapping[str, Any]]] = []
    for piece in pieces:
        start, rows = piece.get("start"), piece.get("rows")
        if type(start) is not int or type(rows) is not int or start != end or rows <= 0:
            return None
        end += rows
        tasks.append((start, rows, piece))
    expected = _EXPECTED.get()
    if not tasks or end != length - 1 or length <= 1:
        return None

    # All ranges are known to be disjoint before any worker can write. The
    # joined array owns its storage, so no read-only view reaches PyTorch.
    # Keep the first read parallel too. Allocate once from a verified header and
    # reject mixed layer counts before copying a piece into its disjoint span.
    lock = Lock()
    out: NDArray[np.uint16] | None = None

    def read(task: tuple[int, int, Mapping[str, Any]]) -> int | None:
        nonlocal out
        start, rows, piece = task
        value = _view(read_verified(directory, piece), rows, expected)
        if value is None:
            return None
        with lock:
            if out is None:
                out = np.empty((end, *value.shape[1:]), dtype="<u2")
        if value.shape[1:] != out.shape[1:]:
            return None
        np.copyto(out[start : start + rows], value, casting="no")
        return rows

    results = list(pool.map(read, tasks))
    if out is None or any(r is None for r in results):
        return None
    # Every worker returned a row count after the format fallback above.
    if sum(cast(list[int], results)) != end:
        raise RuntimeError("First policy routing coverage changed")
    if counters is not None:
        counters["hits"] += 1
    return torch.from_numpy(out)

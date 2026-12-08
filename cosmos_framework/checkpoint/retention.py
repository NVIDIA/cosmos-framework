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

"""Keep-N retention over a checkpoint directory: drop old optimizer state, then whole old iterations.

Two policies every training consumer wants and none should re-implement:

- ``keep_optimizer_last=N``: the optimizer components (``optim/`` DCP directory or ``optim.pt``, and a multi-optimizer
  writer's ``optim_<role>/`` directories) of all but the newest
  N iterations is removed. The model stays, so old checkpoints remain usable for evaluation/export; only exact resume
  needs the optimizer, and only from the latest.
- ``keep_last=N``: all but the newest N iteration directories are removed entirely.

Invariants, shared with the trainers that had their own copies of this logic:

- The checkpoint ``latest_checkpoint.txt`` names is never touched, whatever the policy says: it is the resume target.
- A checkpoint is only reduced once it is *archived* when the caller has an archive (``archived(dirname)``), so a
  local copy is never the only copy lost.
- ``keep <= 0`` disables the policy (keep everything).
- Works on the local filesystem and on ``s3://`` roots through :mod:`easy_io`; rank 0 only.
"""

from __future__ import annotations

import os
import posixpath
from collections.abc import Callable, Iterable

from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log

ITERATION_PREFIX = "iter_"
OPTIMIZER_DCP_DIR = "optim"
OPTIMIZER_FILE = "optim.pt"


def _join(root: str, *parts: str) -> str:
    return posixpath.join(root, *parts) if root.startswith("s3://") else os.path.join(root, *parts)


EPOCH_PREFIX = "epoch_"


def checkpoint_number(name: str, prefix: str = ITERATION_PREFIX) -> int:
    """The number a checkpoint directory name carries (``iter_000000012`` -> 12, ``epoch_3`` -> 3)."""
    return int(name[len(prefix) :])


def list_iterations(root: str, *, backend_key: str | None = None, prefix: str = ITERATION_PREFIX) -> list[str]:
    """The ``<prefix>N`` directory names under ``root``, oldest first by number (``iter_*`` by default; ``epoch_*``
    with :data:`EPOCH_PREFIX` -- the two families are retained independently)."""
    try:
        names = [name.rstrip("/") for name in easy_io.list_dir(root, backend_key=backend_key)]
    except Exception as error:  # noqa: BLE001 -- an unlistable root prunes nothing
        log.warning(f"[retention] could not list {root}: {error}")
        return []
    return sorted(
        (name for name in names if name.startswith(prefix) and name[len(prefix) :].isdigit()),
        key=lambda name: checkpoint_number(name, prefix),
    )


def _ordered(names: list[str], prefix: str, current: int | None) -> tuple[list[str], list[str]]:
    """Split ``names`` into the run's own checkpoints (oldest first) and stale leftovers numbered past ``current``.

    After a resume from an older checkpoint, directories numbered beyond the run's current position are not this
    run's newest checkpoints -- "keep the newest N" by name would keep them and prune what the run just wrote.
    They are retained like the oldest ones: pruned first, never counted towards ``keep_last``.
    """
    if current is None:
        return list(names), []
    live = [name for name in names if checkpoint_number(name, prefix) <= current]
    stale = [name for name in names if checkpoint_number(name, prefix) > current]
    return live, stale


def _exists(path: str, backend_key: str | None) -> bool:
    try:
        return bool(easy_io.exists(path, backend_key=backend_key))
    except Exception as error:  # noqa: BLE001
        log.warning(f"[retention] could not probe {path}: {error}")
        return False


def _remove_tree(path: str, backend_key: str | None) -> None:
    easy_io.rmtree(path, backend_key=backend_key)


def _optimizer_components(component_root: str, backend_key: str | None) -> list[str]:
    """The optimizer components under one component root: the single-optimizer ``optim/`` directory or ``optim.pt``,
    and the per-role ``optim_<role>/`` directories a multi-optimizer writer (the distillation checkpointer: ``optim_net``,
    ``optim_fake_score``, ...) saves next to its ``model_<role>/`` components. Nothing else is touched."""
    found = [
        candidate
        for candidate in (_join(component_root, OPTIMIZER_FILE), _join(component_root, OPTIMIZER_DCP_DIR))
        if _exists(candidate, backend_key)
    ]
    try:
        # Directories only (the object-store backend lists them this way); the role directories are directories.
        names = [name.rstrip("/") for name in easy_io.list_dir(component_root, backend_key=backend_key)]
    except Exception:  # noqa: BLE001 -- an absent or unreadable root holds no role directories
        names = []
    found.extend(_join(component_root, name) for name in sorted(names) if name.startswith(OPTIMIZER_DCP_DIR + "_"))
    return found


def prune_optimizer_state(
    root: str,
    keep_last: int,
    *,
    latest: str | None,
    backend_key: str | None = None,
    archived: Callable[[str], bool] | None = None,
    protected: Iterable[str] = (),
    subdirs: tuple[str, ...] = ("",),
    prefix: str = ITERATION_PREFIX,
    current: int | None = None,
) -> list[str]:
    """Remove the optimizer component from every iteration outside the newest ``keep_last``; return the names touched.

    ``latest`` is the iteration name the pointer names (protected). ``archived(dirname)`` gates each candidate when an
    archive exists. ``protected`` names (a resume source, milestones) are skipped too. ``subdirs`` lets a multi-role
    layout name the per-role directories that hold an optimizer (``("", )`` is the root-level optimizer). ``prefix``
    selects the family (``iter_`` / ``epoch_``); ``current`` is the run's position in that family, so leftovers
    numbered past it count as stale, not newest (see :func:`_ordered`).
    """
    if keep_last <= 0 or not distributed.is_rank0():
        return []
    live, stale = _ordered(list_iterations(root, backend_key=backend_key, prefix=prefix), prefix, current)
    keep = set(live[-keep_last:])
    skip = set(protected) | ({latest} if latest else set())
    touched: list[str] = []
    for name in stale + live:
        if name in keep or name in skip:
            continue
        dirname = _join(root, name)
        if archived is not None and not archived(dirname):
            continue
        for subdir in subdirs:
            component_root = _join(dirname, subdir) if subdir else dirname
            for candidate in _optimizer_components(component_root, backend_key):
                if candidate.endswith(".pt"):
                    easy_io.remove(candidate, backend_key=backend_key)
                else:
                    _remove_tree(candidate, backend_key)
                touched.append(name)
    if touched:
        log.info(f"[retention] removed optimizer state from {sorted(set(touched))} under {root} (keep {keep_last})")
    return sorted(set(touched))


def prune_iterations(
    root: str,
    keep_last: int,
    *,
    latest: str | None,
    backend_key: str | None = None,
    archived: Callable[[str], bool] | None = None,
    protected: Iterable[str] = (),
    prefix: str = ITERATION_PREFIX,
    current: int | None = None,
) -> list[str]:
    """Remove every iteration directory outside the newest ``keep_last``; return the names removed.

    Same guards as :func:`prune_optimizer_state`: the pointer's target, ``protected`` names and, with an archive,
    unarchived directories are kept; ``prefix``/``current`` select the family and mark stale leftovers.
    """
    if keep_last <= 0 or not distributed.is_rank0():
        return []
    live, stale = _ordered(list_iterations(root, backend_key=backend_key, prefix=prefix), prefix, current)
    skip = set(protected) | ({latest} if latest else set())
    removed: list[str] = []
    for name in stale + live[:-keep_last]:
        if name in skip:
            continue
        dirname = _join(root, name)
        if archived is not None and not archived(dirname):
            continue
        _remove_tree(dirname, backend_key)
        removed.append(name)
    if removed:
        log.info(f"[retention] removed iterations {removed} under {root} (keep {keep_last})")
    return removed

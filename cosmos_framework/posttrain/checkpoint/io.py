# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Durable checkpoint component, layout, and path IO."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from typing import Any

from cosmos_framework.posttrain.utils.log import logger

LATEST_FILE = "latest_checkpoint.txt"


def release_page_cache(path: str, *, sync: bool = False) -> bool:
    """Ask the kernel to drop ``path``'s pages from the page cache; best effort, never raises.

    A checkpoint payload is written once, hashed, uploaded, and then only ever read again by a
    resume, so its cached pages are dead weight inside a job cgroup whose limit counts the page
    cache together with anonymous memory. ``sync=True`` flushes dirty pages first (``fsync``), which
    is what makes a just-written file droppable at all. Returns whether the advice was issued;
    ``False`` where ``posix_fadvise`` is unavailable or the file could not be opened or advised.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or flag is None:
        logger.debug(f"page cache release unavailable on this platform: {path}")
        return False
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError as error:
        logger.debug(f"page cache release skipped ({error}): {path}")
        return False
    try:
        if sync:
            os.fsync(descriptor)
        fadvise(descriptor, 0, 0, flag)
    except OSError as error:
        logger.debug(f"page cache release failed ({error}): {path}")
        return False
    finally:
        os.close(descriptor)
    logger.debug(f"page cache released{' after fsync' if sync else ''}: {path}")
    return True


def fsync_directory(path: str) -> None:
    """Persist prior renames and directory-entry updates."""
    directory_fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def atomic_write_json(
    path: str,
    payload: Mapping[str, Any],
    *,
    sync_dir: bool = True,
    mode: int | None = None,
    allow_nan: bool = True,
) -> None:
    """Durably replace JSON; unique temporary files allow independent concurrent publishers.

    ``mode`` optionally restricts controller/credential records without changing
    existing checkpoint callers' umask-based permissions or JSON behavior.
    """
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        opener = None if mode is None else lambda name, flags: os.open(name, flags, mode)
        with open(temporary, "x", encoding="utf-8", opener=opener) as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"), allow_nan=allow_nan)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if sync_dir:
            fsync_directory(os.path.dirname(path) or ".")
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def atomic_write_bytes(path: str, payload: bytes) -> None:
    """Durably replace exact bytes through a same-directory temporary."""
    temporary = path + ".part"
    with open(temporary, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fsync_directory(os.path.dirname(path))


def update_latest(iter_dir: str) -> None:
    """Durably point a checkpoint root at one complete iteration directory."""
    root = os.path.dirname(os.path.abspath(iter_dir))
    pointer = os.path.join(root, LATEST_FILE)
    # Two publishers may point the root at the same checkpoint at once (the winner of an external-copy promotion and
    # the peer that reuses it): each writes its own same-directory temporary, so the second rename cannot find the
    # first one's name already consumed. fsync, then replace, as before.
    temporary = f"{pointer}.{os.getpid()}-{uuid.uuid4().hex}.tmp"
    with open(temporary, "w") as handle:
        handle.write(os.path.basename(iter_dir) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, pointer)  # Readers never observe a torn pointer.
    fsync_directory(root)


def write_component_files(iter_dir: str, components: dict[str, dict | None]) -> bool:
    """Write non-empty consolidated components and report whether anything landed."""
    import torch

    wrote = False
    # trainer.pt is also the pointer-less completion witness: write it only after data and weights.
    ordered = sorted(components, key=lambda name: name == "trainer")
    witness = os.path.join(iter_dir, "trainer.pt")
    rewrites_other_components = any(state for name, state in components.items() if name != "trainer")
    if components.get("trainer") and rewrites_other_components and os.path.exists(witness):
        # A save retried into an existing directory must not leave the earlier witness vouching for
        # components it is about to replace; an interruption then leaves the directory incomplete.
        os.unlink(witness)
        fsync_directory(iter_dir)
    for name in ordered:
        state = components[name]
        if not state:
            continue
        os.makedirs(iter_dir, exist_ok=True)
        path = os.path.join(iter_dir, f"{name}.pt")
        if name == "trainer":
            temporary = os.path.join(iter_dir, ".trainer.pt.tmp")
            try:
                with open(temporary, "wb") as handle:
                    torch.save(state, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
                fsync_directory(iter_dir)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        else:
            torch.save(state, path)
        wrote = True
    return wrote


def load_component(iter_dir: str, name: str) -> dict | None:
    """Load a consolidated component, or return ``None`` when it was not saved.

    ``mmap=True`` is load-bearing: every rank reads checkpoints that can exceed 100 GB, and mmap
    allows their tensors to share the filesystem page cache instead of materializing one full copy
    per rank.
    """
    import torch

    path = os.path.join(iter_dir, f"{name}.pt")
    if not os.path.isfile(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def component_kind(iter_dir: str, name: str) -> str | None:
    """Return ``pt``, ``dcp``, or ``None`` for one checkpoint component."""
    if os.path.isfile(os.path.join(iter_dir, f"{name}.pt")):
        return "pt"
    if os.path.isdir(os.path.join(iter_dir, name)):
        return "dcp"
    return None


def save_component_dcp(iter_dir: str, name: str, state: dict) -> None:
    """Collectively save one sharded DCP component."""
    # Previous async archive/retention may still be pruning. Join it before the next DCP directory
    # appears, or that retention pass could mistake this in-progress save for a completed iter.
    from cosmos_framework.posttrain.checkpoint.worker import wait_for_pending

    wait_for_pending()
    import torch
    import torch.distributed.checkpoint as dcp

    # DCP may initialize a separate NCCL communicator. Its CUDA allocations bypass PyTorch's
    # allocator, so release unused blocks left by long-sequence training/full-model gathering.
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    dcp.save(state, checkpoint_id=os.path.join(iter_dir, name))


def load_component_dcp(iter_dir: str, name: str, state: dict, *, allow_partial: bool = False) -> bool:
    """Load one DCP component in place, optionally allowing lazy optimizer entries."""
    import torch.distributed.checkpoint as dcp

    path = os.path.join(iter_dir, name)
    if not os.path.isdir(path):
        return False
    from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner

    dcp.load(state, checkpoint_id=path, planner=ExpertLayoutLoadPlanner(allow_partial_load=allow_partial))
    return True


#: The framework checkpointer's in-progress mark (``cosmos_framework.checkpoint.dcp.SAVING_MARKER``), spelled here so
#: this light module does not import the framework writer (which pulls its runtime/profiling stack); the store tests
#: assert the two names agree.
FRAMEWORK_SAVING_MARKER = "checkpoint_saving.json"
#: Written by the manager when it retires a complete directory's ``trainer.pt`` for a same-directory rewrite, removed
#: when the rewrite's control files land: the posttrain-side counterpart of the framework's saving mark.
REWRITE_MARKER = "checkpoint_rewriting.json"


def mid_rewrite(iter_dir: str) -> bool:
    """Whether a save into ``iter_dir`` is still in progress (the framework writer's saving mark or the manager's
    rewrite mark is there): nothing in it is resumable yet, whatever else it holds."""
    return os.path.isfile(os.path.join(iter_dir, FRAMEWORK_SAVING_MARKER)) or os.path.isfile(
        os.path.join(iter_dir, REWRITE_MARKER)
    )


def is_complete_iter_dir(iter_dir: str) -> bool:
    """Return whether a pointer-less ``iter_*`` directory is minimally resumable."""
    # DCP creates model/ before the final trainer.pt commit. Requiring both prevents pointer-loss
    # fallback from choosing a higher interrupted save over the preceding complete checkpoint.
    if mid_rewrite(iter_dir):
        return False
    trainer_exists = os.path.isfile(os.path.join(iter_dir, "trainer.pt"))
    model_exists = os.path.isfile(os.path.join(iter_dir, "model.pt")) or os.path.isdir(os.path.join(iter_dir, "model"))
    return trainer_exists and model_exists


def checkpoint_trainer_iteration(path: str) -> int:
    """The optimizer iteration a resumable checkpoint committed, read from its trainer state.

    A checkpoint directory carries it in ``trainer.pt`` (the control component every complete ``iter_*`` commits
    last, in the consolidated and the DCP layout alike); a legacy single-file checkpoint carries it at the top
    level of the saved mapping. ``optimizer_step`` is the durable clock and ``iter`` its legacy spelling; the
    trainer writes them identical and its restore refuses a checkpoint where they differ, so the same holds here.
    Tensors are memory-mapped, never materialized: only the two small integers are read.

    Raises:
        ValueError: when ``path`` holds no readable trainer state or that state records no valid iteration. The
            caller must treat that as "unknown", never as zero.
    """
    import torch

    if path.startswith("s3://"):
        raise ValueError(f"trainer state at {path!r} is not readable locally")
    if os.path.isdir(path):
        source = "trainer.pt"
        state = load_component(path, "trainer")
        if state is None:
            raise ValueError(f"checkpoint directory {path!r} holds no trainer.pt")
    elif os.path.isfile(path):
        source = "the legacy checkpoint file"
        try:
            state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception as error:  # noqa: BLE001 -- an unreadable checkpoint is one whose iteration is unknown
            raise ValueError(f"legacy checkpoint file {path!r} could not be read: {error}") from error
    else:
        raise ValueError(f"checkpoint {path!r} does not exist")
    if not isinstance(state, Mapping):
        raise ValueError(f"{source} at {path!r} is not a mapping of trainer state")
    clocks = {key: state[key] for key in ("optimizer_step", "iter") if key in state}
    if not clocks:
        raise ValueError(f"{source} at {path!r} records neither optimizer_step nor iter")
    for key, value in clocks.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{source} at {path!r} records an invalid {key}: {value!r}")
    if len(set(clocks.values())) != 1:
        raise ValueError(
            f"{source} at {path!r} records optimizer_step {clocks['optimizer_step']} but iter {clocks['iter']}"
        )
    return next(iter(clocks.values()))


def latest_dir(ckpt_root: str) -> str | None:
    """Resolve the latest complete iteration directory under a checkpoint root."""
    pointer = os.path.join(ckpt_root, LATEST_FILE)
    if os.path.isfile(pointer):
        with open(pointer) as handle:
            name = handle.read().strip()
        candidate = os.path.join(ckpt_root, name)
        # A pointer to a directory left mid-rewrite (the manager retired its witness, or the framework writer's saving
        # mark is still there) is not a resumable checkpoint: fall back to the newest complete one, as without a
        # pointer. Anything else the pointer names (a model-only save, a legacy single file) is taken as before.
        if os.path.isfile(candidate) or (os.path.isdir(candidate) and not mid_rewrite(candidate)):
            return candidate
    if not os.path.isdir(ckpt_root):
        return None
    iterations = sorted(
        name
        for name in os.listdir(ckpt_root)
        if name.startswith("iter_") and is_complete_iter_dir(os.path.join(ckpt_root, name))
    )
    return os.path.join(ckpt_root, iterations[-1]) if iterations else None


_RUN_TS_RE = None


def resolve_run_ts(name_dir: str, resume: str, *, now: str | None = None) -> str:
    """Adopt or mint the timestamp identifying one run attempt."""
    global _RUN_TS_RE
    if _RUN_TS_RE is None:
        import re

        _RUN_TS_RE = re.compile(r"^\d{14}$")
    if os.path.isdir(os.path.join(name_dir, "checkpoints")):
        return ""
    fresh = not resume or resume == "off"
    if not fresh and resume != "auto":
        marker = os.path.abspath(resume)
        root = os.path.abspath(name_dir) + os.sep
        if marker.startswith(root):
            timestamp = marker[len(root) :].split(os.sep, 1)[0]
            if _RUN_TS_RE.match(timestamp):
                return timestamp
    if not fresh and os.path.isdir(name_dir):
        existing = sorted(name for name in os.listdir(name_dir) if _RUN_TS_RE.match(name))
        if existing:
            return existing[-1]
    if now is not None:
        return now
    from datetime import datetime

    return datetime.now().strftime("%Y%m%d%H%M%S")


def resolve_resume(resume: str, ckpt_root: str) -> str | None:
    """Resolve ``off``, ``auto``, or an explicit checkpoint path."""
    if not resume or resume == "off":
        return None
    if resume == "auto":
        return latest_dir(ckpt_root)
    if os.path.isdir(resume) or os.path.isfile(resume):
        return resume
    raise FileNotFoundError(
        f"rl.resume={resume!r} does not exist (expected an iter_* checkpoint dir, a legacy "
        ".pt file, or 'auto'). Refusing to silently start from scratch."
    )


def _renameat2_noreplace(source: str, target: str) -> None:
    """``renameat2(RENAME_NOREPLACE)``: the kernel primitive, where the filesystem implements it.

    Raises ``OSError(ENOTSUP)`` when the host or the filesystem does not (Lustre reports ``EOPNOTSUPP`` for a
    directory rename with the flag), ``EEXIST``/``ENOTEMPTY`` when ``target`` exists.
    """
    import ctypes
    import errno

    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOTSUP, "atomic no-replace directory rename is unavailable on this host", target)
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    result = renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1)
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory rename is unsupported by this kernel or filesystem",
                target,
            )
        raise OSError(error_number, os.strerror(error_number), target)


def is_empty_directory(path: str) -> bool:
    """Whether ``path`` is an empty directory. A checkpoint directory is never empty, so an empty target is treated
    as absent by the external-copy preparation and is what POSIX ``rename(2)`` may replace during promotion."""
    try:
        with os.scandir(path) as entries:
            return next(entries, None) is None
    except NotADirectoryError:
        return False
    except FileNotFoundError:
        return False


def rename_directory_noreplace(source: str, target: str) -> None:
    """Rename a directory into place without replacing an existing checkpoint there.

    A check followed by ``os.rename`` is unsafe: a competing process can create ``target`` between them. The kernel
    primitive ``renameat2(RENAME_NOREPLACE)`` is used where the filesystem implements it; where it does not (Lustre,
    the shared filesystem the training runs sit on, rejects it for directories), plain POSIX ``rename(2)`` gives the
    guarantee that matters here: it replaces only an EMPTY target directory, atomically, and fails with
    ``EEXIST``/``ENOTEMPTY`` for anything else, so of two promotions into one target exactly one wins and the other
    keeps its ``source`` in place. A checkpoint directory is never empty, so an empty target is never a checkpoint
    that could be replaced (:func:`is_empty_directory`); on the kernel-primitive path, which refuses even an empty
    target, the same plain rename replaces it.
    """
    import errno

    try:
        _renameat2_noreplace(source, target)
        return
    except OSError as error:
        if error.errno == errno.ENOTSUP:
            os.rename(source, target)
            return
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not is_empty_directory(target):
            raise
    # The kernel primitive refuses any existing target, an empty directory included; that is not a checkpoint, so
    # it is replaced the way the fallback replaces it (and a peer that filled it meanwhile makes this fail too).
    os.rename(source, target)

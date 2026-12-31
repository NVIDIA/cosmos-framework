# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One uploader per host for full DCP checkpoints on a shared filesystem."""

from __future__ import annotations

import os
import re
import socket
import time
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.checkpoint.archive.marker import MARKER_NAME, write_marker
from cosmos_framework.posttrain.checkpoint.worker import remote_writers_finished, start_background_write
from cosmos_framework.posttrain.utils import object_store
from cosmos_framework.posttrain.utils.dist import broadcast_from_rank0, rank_any
from cosmos_framework.posttrain.utils.log import logger

if TYPE_CHECKING:
    from torch.distributed import Store

_SHARD = re.compile(r"[^/]+/__(\d+)_\d+\.distcp")
_WITNESSES = ("trainer.pt", "checkpoint_complete.json")
_MAX_ATTEMPTS = 3
_RETRY_DELAY_S = 0.5


def _inventory(iter_dir: str) -> dict[str, int]:
    """A directory listing failure must never turn a partial archive into a pruning receipt."""

    def fail(error: OSError) -> None:
        raise error

    files: dict[str, int] = {}
    for root, _, names in os.walk(iter_dir, onerror=fail):
        for name in names:
            path = os.path.join(root, name)
            relative = os.path.relpath(path, iter_dir).replace(os.sep, "/")
            if relative not in (MARKER_NAME, MARKER_NAME + ".tmp"):
                files[relative] = os.path.getsize(path)
    if "model.pt" not in files and any(path.startswith(("model/", "optim/")) for path in files):
        for component in ("model", "optim"):
            if f"{component}/.metadata" not in files or not any(
                path.startswith(component + "/") and path.endswith(".distcp") for path in files
            ):
                raise ValueError(f"incomplete DCP archive inventory for {component}")
    return files


def _partition(inventory: dict[str, int], hosts: Sequence[str]) -> dict[int, list[str]]:
    """DCP uses WORLD writer ranks. Ranks on one host need not be contiguous."""
    leaders: dict[str, int] = {}
    owners = [leaders.setdefault(host, rank) for rank, host in enumerate(hosts)]
    paths: dict[int, list[str]] = {leader: [] for leader in leaders.values()}
    for path in sorted(inventory):
        if path in _WITNESSES:
            continue
        match = _SHARD.fullmatch(path)
        if path.endswith(".distcp") and (not match or int(match[1]) >= len(owners)):
            raise ValueError(f"no DCP writer host for {path}")
        owner = owners[int(match[1])] if match else 0
        paths[owner].append(path)
    return paths


def _receipt_store(generation: str, iter_dir: str) -> Store | None:
    """Converge setup before any transfer. Only ranks without a usable store retry."""
    import torch.distributed as dist

    store = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if store is None:
            try:
                get_store = getattr(dist.group.WORLD, "get_group_store", None)
                if get_store is None:
                    from torch.distributed.distributed_c10d import _get_default_store

                    get_store = _get_default_store
                candidate = dist.PrefixStore(f"posttrain/archive/{generation}", get_store())
                # PrefixStore construction alone does not contact the server.
                if candidate.check([str(dist.get_rank())]):
                    raise RuntimeError("unexpected receipt for a new archive generation")
                store = candidate
            except Exception as error:  # noqa: BLE001 -- all peers must vote even on setup failure
                logger.warning(f"checkpoint receipt store attempt {attempt}/{_MAX_ATTEMPTS} failed: {error}")
        if not rank_any(store is None):
            return store
        if attempt < _MAX_ATTEMPTS:
            time.sleep(_RETRY_DELAY_S * attempt)
    if dist.get_rank() == 0:
        logger.warning(
            f"skipping archive of {iter_dir} after {_MAX_ATTEMPTS} receipt store attempts; "
            "keeping the local checkpoint and optimizer"
        )
    return None


def _upload(
    iter_dir: str,
    upload: dict[str, Any],
    identity: dict[str, str],
    inventory: dict[str, int],
    paths: dict[int, list[str]],
    rank: int,
    store: Store,
    on_success: Callable[[], None],
) -> None:
    """Each remote leader acknowledges its exact assignment. Only rank zero may publish or prune."""
    start = time.monotonic()

    def send(files: list[str]) -> None:
        if not files:
            return
        count = object_store.upload_prefix(
            iter_dir,
            identity["bucket"],
            identity["prefix"],
            credentials=upload.get("credentials") or object_store.DEFAULT_CREDENTIALS,
            relative_paths=files,
            overwrite=True,
            retry_attempts=_MAX_ATTEMPTS,
        )
        if count != len(files):
            raise RuntimeError(f"rank {rank} uploaded {count} of {len(files)} checkpoint files")

    try:
        success = False
        try:
            name = os.path.basename(os.path.abspath(iter_dir))
            if object_store.upload_destination_identity(upload, name) != identity:
                raise RuntimeError(f"checkpoint archive destination differs on rank {rank}")
            send(paths[rank])
            success = True
        finally:
            if rank:
                # Wait for a store reply before exiting. A fire-and-forget TCPStore.set
                # could race the main threads' vote that all remote writers have exited.
                store.compare_set(str(rank), "", "ok" if success else "failed")
        if rank:
            return

        # Use nonblocking store probes: a blocking get can hold the training rendezvous client's mutex.
        keys = [str(leader) for leader in paths if leader]
        while not store.check(keys):
            if remote_writers_finished():
                if not store.check(keys):
                    raise RuntimeError("missing checkpoint upload acknowledgements after workers finished")
                break
            time.sleep(0.25)
        failed = [key for key in keys if store.get(key) != b"ok"]
        if failed:
            raise RuntimeError(f"checkpoint upload failed on ranks {failed}")
        if _inventory(iter_dir) != inventory:
            raise RuntimeError("local checkpoint inventory changed during upload")
        for witness in _WITNESSES:
            if witness in inventory:
                send([witness])
        files = {path: {"size": size, "sha256": None} for path, size in inventory.items()}
        write_marker(iter_dir, destination=identity, files=files)
    except Exception as error:  # noqa: BLE001 -- secondary archives are best effort
        logger.warning(f"checkpoint upload failed ({error}); keeping the local copy")
        return
    elapsed = time.monotonic() - start
    size = sum(inventory.values())
    logger.info(
        f"parallel checkpoint upload done: {iter_dir}, {len(paths)} nodes, {len(files)} files, "
        f"{size} bytes in {elapsed:.2f}s ({size / elapsed / 1e9:.3f} GB/s)"
    )
    on_success()


def start_parallel_archive(iter_dir: str, upload: dict[str, Any], on_success: Callable[[], None]) -> bool:
    """Return False only for a single host. Multi-host failures consume and skip the archive."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return False
    hosts = [""] * dist.get_world_size()
    dist.all_gather_object(hosts, socket.gethostname())
    if len(set(hosts)) == 1:
        return False

    def prepare() -> tuple[str, dict[str, int], dict[str, str], dict[int, list[str]]] | None:
        try:
            inventory = _inventory(iter_dir)
            identity = object_store.upload_destination_identity(upload, os.path.basename(os.path.abspath(iter_dir)))
            return uuid.uuid4().hex, inventory, identity, _partition(inventory, hosts)
        except Exception as error:  # noqa: BLE001 -- a missing credential must not abort training
            logger.warning(f"checkpoint upload failed ({error}); keeping the local copy")
            return None

    plan = broadcast_from_rank0(prepare, context="checkpoint archive inventory")
    if plan is None:
        return True
    generation, inventory, identity, paths = plan
    store = _receipt_store(generation, iter_dir)
    if store is None:
        return True
    rank = dist.get_rank()
    start_background_write(
        _upload,
        (iter_dir, upload, identity, inventory, paths, rank, store, on_success),
        context="parallel checkpoint archive launch",
        active=rank in paths,
    )
    return True

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Process-local TransferQueue clients for immutable rows and namespace cleanup."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from cosmos_framework.posttrain.storage.config import STORAGE_HANDLE_ENV, StorageHandle
from cosmos_framework.posttrain.storage.simple_storage import connect_shards
from cosmos_framework.posttrain.storage.types import RowRef, StorageUri

if TYPE_CHECKING:
    import torch


class StorageClient:
    """Fork-safe, thread-safe client backed by `K` real `TransferQueueClient` instances."""

    def __init__(self, handle: StorageHandle) -> None:
        self.handle = handle
        self._token = Path(handle.token_file).read_text().strip()
        if not self._token:
            raise ValueError(f"Empty storage token file: {handle.token_file}")
        self._lock = threading.Lock()
        self._shard_locks: list[threading.Lock] = []
        self._pid: int | None = None
        self._tq_clients: list[Any] = []
        self._pool: ThreadPoolExecutor | None = None
        self._write_slots = threading.BoundedSemaphore(16)

    @property
    def launch_id(self) -> str:
        return self.handle.launch_id

    def _router_request(self, path: str, *, method: str = "GET", timeout: float = 30.0) -> dict[str, Any]:
        request = urllib.request.Request(
            self.handle.router_url.rstrip("/") + path,
            headers={"Authorization": f"Bearer {self._token}"},
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            exc.add_note(exc.read(1024).decode(errors="replace"))
            raise

    def check_health(self, timeout: float) -> None:
        """Probe this launch's router without opening data connections or listing keys."""
        health = self._router_request("/health", timeout=timeout)
        if health.get("launch_id") != self.launch_id or health.get("status") != "ok":
            raise RuntimeError(f"Storage router for launch {self.launch_id} is unavailable")

    def _ensure_connected(self) -> tuple[list[Any], ThreadPoolExecutor]:
        cur_pid = os.getpid()
        if self._pid != cur_pid or not self._tq_clients or self._pool is None:
            with self._lock:
                if self._pid != cur_pid or not self._tq_clients or self._pool is None:
                    topo = self._router_request("/describe")
                    if topo["launch_id"] != self.handle.launch_id:
                        raise RuntimeError(
                            f"StorageRouter launch_id {topo['launch_id']!r} != handle {self.handle.launch_id!r}"
                        )
                    shards = sorted(topo["shards"], key=lambda s: int(s["shard_id"]))
                    if topo["backend"] != self.handle.backend:
                        raise RuntimeError("Storage backend changed during startup")
                    clients = connect_shards(shards, "client")

                    self._tq_clients = clients
                    self._shard_locks = [threading.Lock() for _ in clients]
                    self._pool = ThreadPoolExecutor(max_workers=min(32, max(4, len(clients))))
                    self._write_slots = threading.BoundedSemaphore(16)
                    self._pid = cur_pid
        return self._tq_clients, self._pool

    def pick_shard(self, key_hint: str) -> int:
        """Use the same cluster-wide placement on every producer and reader."""
        clients, _ = self._ensure_connected()
        return int(hashlib.sha256(key_hint.encode()).hexdigest()[:16], 16) % len(clients)

    def put_row_at_key(
        self,
        shard_id: int,
        namespace: str,
        row_key: str,
        cols: Mapping[str, bytes | torch.Tensor],
    ) -> StorageUri:
        """Write a single row. Byte columns use the same native tensor transport."""
        import torch
        from tensordict import TensorDict

        fields = {}
        for name, value in cols.items():
            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu().contiguous()
            elif value:
                tensor = torch.frombuffer(bytearray(value), dtype=torch.uint8)
            else:
                tensor = torch.empty(0, dtype=torch.uint8)
            fields[name] = tensor.unsqueeze(0)
        batch = TensorDict(fields, batch_size=[1])
        clients, _ = self._ensure_connected()
        client = clients[shard_id]
        with self._shard_locks[shard_id]:
            meta = client.kv_retrieve_meta(keys=[row_key], partition_id=namespace, create=True)
            client.put(data=batch, metadata=meta)
        return StorageUri.for_row(self.launch_id, RowRef(namespace, shard_id, row_key))

    def put_async(self, ref: RowRef, fields: Mapping[str, bytes | torch.Tensor]) -> bool:
        """Queue owned, immutable row fields. Return False if all background write slots are busy."""
        _, pool = self._ensure_connected()
        slots = self._write_slots
        if not slots.acquire(blocking=False):
            return False

        def write() -> None:
            try:
                self.put_row_at_key(ref.shard_id, ref.namespace, ref.key, fields)
            except Exception:
                logging.getLogger(__name__).exception("Background PUT failed for %s/%s", ref.namespace, ref.key)
            finally:
                slots.release()

        try:
            pool.submit(write)
        except BaseException:
            slots.release()
            raise
        return True

    def sft_stats(self) -> dict[str, int]:
        """Live launch-wide SFT payload accounting, excluding RL and transport buffers."""
        return self._router_request("/sft/stats")

    def put_sft_row(self, ref: RowRef, payload: bytes) -> StorageUri:
        """Reserve once across producers. Only the owner transfers payload bytes directly to the shard."""
        ns = urllib.parse.quote(ref.namespace, safe="")
        key = urllib.parse.quote(ref.key, safe="")
        route = f"/namespaces/{ns}/sft/{key}/{uuid4().hex}/{len(payload)}"

        def update(action: str) -> str:
            return self._router_request(f"{route}/{action}", method="POST", timeout=10)["status"]

        attempted = False
        field = "blob" if ref.key.startswith("sft/") else "sft_snapshot"
        try:
            status = update("reserve")
            if status == "write":
                attempted = True
                self.put_row_at_key(ref.shard_id, ref.namespace, ref.key, {field: payload})
                try:
                    status = update("commit")
                except OSError:
                    # Never resend the blob because the router acknowledgement was lost.
                    status = update("commit")
            elif status == "probe":
                # The owner may have completed its PUT without reaching the router. Never issue
                # a second PUT for this key, even if the original is still in progress.
                if not self.tensor_fields_ready(ref, (field,)):
                    raise ValueError("Unconfirmed SFT row is unavailable")
                (stored,) = self.get_rows_raw_cols([ref], [field])
                if stored[field] != payload:
                    raise ValueError("Unconfirmed SFT payload differs from its retry")
                status = update("confirm")
        except BaseException as error:
            try:
                update("uncertain" if attempted else "abort")
            except Exception as cleanup:
                error.add_note(f"SFT reservation reconciliation failed: {cleanup}")
            raise
        if status != "ready":
            raise ValueError(f"Optional SFT storage rejected payload: {status}")
        return StorageUri.for_row(self.launch_id, ref)

    def _ready_fields(self, shard: int, ns: str, keys: list[str]) -> dict[str, list[str]]:
        clients, _ = self._ensure_connected()
        client = clients[shard]
        with self._shard_locks[shard]:
            return client._run_coroutine(client.async_kv_exists(keys=keys, partition_id=ns))

    def tensor_fields_ready(self, ref: RowRef, fields: Sequence[str]) -> bool:
        """Probe a content-addressed row without transferring payloads."""
        ready = self._ready_fields(ref.shard_id, ref.namespace, [ref.key])
        return set(fields).issubset(ready.get(ref.key) or ())

    def wait_ready(
        self, shard: int, namespace: str, keys: list[str], fields: Sequence[str], *, timeout: float = 5.0
    ) -> None:
        """Poll the metadata controller until all required fields are available."""
        wanted = set(fields)
        if not wanted:
            raise ValueError("Expected at least one field")
        deadline = time.monotonic() + timeout
        delay = 0.002
        while keys:
            ready = self._ready_fields(shard, namespace, keys)
            keys = [k for k in keys if not wanted.issubset(ready.get(k, ()))]
            if keys:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Unpublished fields in {namespace}: {len(keys)} missing, first {keys[0]}")
                time.sleep(min(remaining, delay))
                delay = min(0.05, delay * 2)

    def tensor_batches(
        self, groups: Mapping[tuple[int, str, tuple[str, ...]], list[str]]
    ) -> dict[tuple[int, str, tuple[str, ...]], Any]:
        """Read immutable tensors. Callers must keep these keys alive until this batch completes."""
        if not groups:
            return {}
        clients, pool = self._ensure_connected()

        def fetch(group: tuple[int, str, tuple[str, ...]]) -> Any:
            sid, partition, fields = group
            client = clients[sid]
            keys = groups[group]
            meta = client.kv_retrieve_meta(keys=keys, partition_id=partition, create=False)
            if meta.size != len(keys):
                raise KeyError(f"Missing keys in {partition!r} on TQ shard {sid}: got {meta.size}/{len(keys)}")
            batch = client.get_data(meta.select_fields(list(fields)))
            if any(field not in batch.keys() for field in fields):
                raise KeyError(f"Missing tensor field on shard {sid} of {partition}")
            return batch

        if len(groups) == 1:
            group = next(iter(groups))
            return {group: fetch(group)}
        return dict(zip(groups, pool.map(fetch, groups), strict=True))

    def get_rows_raw_cols(
        self,
        uris_or_refs: Sequence[str | StorageUri | RowRef],
        col_names: Sequence[str],
    ) -> list[dict[str, bytes]]:
        """Read byte columns in request order, fetching each distinct row once."""
        refs: list[RowRef] = []
        for item in uris_or_refs:
            if isinstance(item, RowRef):
                refs.append(item)
            else:
                uri = StorageUri.parse(item) if isinstance(item, str) else item
                if uri.launch_id != self.launch_id:
                    raise ValueError(f"Stale StorageUri launch_id {uri.launch_id!r} != {self.launch_id!r}")
                refs.append(uri.to_row_ref())

        fields = tuple(col_names)
        groups: dict[tuple[int, str, tuple[str, ...]], list[str]] = {}
        for ref in dict.fromkeys(refs):
            groups.setdefault((ref.shard_id, ref.namespace, fields), []).append(ref.key)
        rows = {}
        for group, batch in self.tensor_batches(groups).items():
            shard, namespace, _ = group
            columns = [batch[name].unbind() for name in fields]
            for key, *values in zip(groups[group], *columns, strict=True):
                rows[RowRef(namespace, shard, key)] = {
                    name: value.contiguous().numpy().tobytes() for name, value in zip(fields, values, strict=True)
                }
        return [rows[ref].copy() for ref in refs]

    def clear_namespace(self, namespace: str) -> None:
        """Release one collection after its last consumer finishes."""
        name = urllib.parse.quote(namespace, safe="")
        self._router_request(f"/namespaces/{name}/clear", method="POST", timeout=3600.0)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for c in self._tq_clients:
            c.close()
        self._tq_clients.clear()


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_CLIENT: StorageClient | None = None
_DEFAULT_CLIENT_PID: int | None = None
_DEFAULT_READY_PATH: str | None = None


def get_storage_client(ready_file: str | Path | None = None) -> StorageClient:
    """Return the per-process singleton `StorageClient` bound to `POSTTRAIN_STORAGE_HANDLE`."""
    global _DEFAULT_CLIENT, _DEFAULT_CLIENT_PID, _DEFAULT_READY_PATH
    path_str = str(ready_file or os.environ.get(STORAGE_HANDLE_ENV, "")).strip()
    if not path_str:
        raise RuntimeError(f"{STORAGE_HANDLE_ENV} is not set")
    cur_pid = os.getpid()
    if _DEFAULT_CLIENT is None or _DEFAULT_CLIENT_PID != cur_pid or _DEFAULT_READY_PATH != path_str:
        with _DEFAULT_LOCK:
            if _DEFAULT_CLIENT is None or _DEFAULT_CLIENT_PID != cur_pid or _DEFAULT_READY_PATH != path_str:
                if _DEFAULT_CLIENT is not None and _DEFAULT_CLIENT_PID == cur_pid:
                    _DEFAULT_CLIENT.close()
                handle = StorageHandle.from_ready_file(path_str)
                _DEFAULT_CLIENT = StorageClient(handle)
                _DEFAULT_CLIENT_PID = cur_pid
                _DEFAULT_READY_PATH = path_str
    return _DEFAULT_CLIENT


def close_default_client(*, ready_file: str | Path | None = None) -> None:
    """Drain this process's client, optionally only when it belongs to a specific run."""
    global _DEFAULT_CLIENT, _DEFAULT_CLIENT_PID, _DEFAULT_READY_PATH
    with _DEFAULT_LOCK:
        if ready_file is not None and _DEFAULT_READY_PATH != str(ready_file):
            return
        if _DEFAULT_CLIENT is not None:
            _DEFAULT_CLIENT.close()
            _DEFAULT_CLIENT = None
            _DEFAULT_CLIENT_PID = None
            _DEFAULT_READY_PATH = None

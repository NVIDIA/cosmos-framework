# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare image/video/multiview caches with disjoint scans before workers start.

Node representatives cooperate in groups of at most 16 nodes; each group scans
the full cache and retains only its globally owned rows. Fragment slices preserve
the table's order; prefix sums of survivor counts recover global filtered
positions; each node then receives its contiguous div-sharded range, identical to
independent preparation. When there are too few rows, modulo assignments expand to
consecutive rows using the same rule as independent preparation, ensuring at least
32 distinct rows per worker (or the whole population if smaller).

Enable with ``dataloader_train.distributed_row_index_cache=true``. Every training
rank must enter preparation in the same order, before eager or lazy worker
startup. Action's window-index preparation is not part of this protocol.

Logs report fragment ownership, input/surviving counts, exchange counts and
timings, and each final file's SHA256. Only metadata/counts are all-gathered;
row IDs use bounded CPU all-to-all transfers and media is never fetched here.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from cosmos_framework.datasets.generator.lance import node_local_row_index_cache as local_cache
from cosmos_framework.runtime.logging import log

_EXCHANGE_ROWS = 1_048_576
_COLLABORATION_NODES = 16
_TIMEOUT = timedelta(hours=1)


@contextmanager
def _scratch_directory(entry: Path) -> Iterator[Path]:
    # Serialize creation and cleanup; the per-directory lock protects live builders.
    with ExitStack() as stack:
        with local_cache._exclusive_lock(entry / "materialize.lock", _TIMEOUT.total_seconds(), "scratch cleanup"):
            for stale in entry.glob("distributed-index-*"):
                with (stale / "active.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    shutil.rmtree(stale)
            scratch = Path(tempfile.mkdtemp(prefix="distributed-index-", dir=entry))
            lock = stack.enter_context((scratch / "active.lock").open("a"))
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield scratch
        finally:
            with local_cache._exclusive_lock(entry / "materialize.lock", _TIMEOUT.total_seconds(), "scratch cleanup"):
                shutil.rmtree(scratch)


def _gather(value: Any, group: dist.ProcessGroup) -> list[Any]:
    gathered: list[Any] = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, value, group=group)
    return gathered


def _check_errors(error: str | None, group: dist.ProcessGroup) -> None:
    errors = _gather(error, group)
    if any(errors):
        raise RuntimeError(f"Distributed row-index preparation failed: {errors}")


@contextmanager
def _local_phase(group: dist.ProcessGroup) -> Iterator[None]:
    """Finish local work on every representative before entering another collective.

    The body must not contain collectives: a local exception would skip them.
    """
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _check_errors(error, group)


def _overlap(start: int, stop: int, owned_start: int, owned_stop: int) -> int:
    """Count the positions shared by two half-open intervals."""
    return max(0, min(stop, owned_stop) - max(start, owned_start))


def _checksum(values: np.ndarray) -> tuple[int, int]:
    return int(values.sum(dtype=np.uint64)), int(np.bitwise_xor.reduce(values, initial=np.uint64(0)))


def _combined_checksum(checksums: list[tuple[int, int]]) -> tuple[int, int]:
    total, xor = 0, 0
    for value_sum, value_xor in checksums:
        total = (total + value_sum) % (1 << 64)
        xor ^= value_xor
    return total, xor


def _redistribute(
    values: np.ndarray,
    counts: list[int],
    nodes: list[tuple[int, int]],
    total_slots: int,
    group: dist.ProcessGroup,
    output: Path,
    chunk_rows: int = _EXCHANGE_ROWS,
    amplify_partitions: bool = True,
    copy_small_partitions: bool = False,
) -> int:
    """Bound memory and preserve source order even across multiple exchange rounds."""
    started = time.monotonic()
    index = dist.get_rank(group)
    offsets = np.cumsum([0, *counts], dtype=np.int64)
    with _local_phase(group):
        amplified_positions = [
            local_cache._amplified_node_positions(
                int(offsets[-1]), total_slots, start, count, amplify_partitions, copy_small_partitions
            )
            for start, count in nodes
        ]
        local_positions = amplified_positions[index]
        # Without amplification each node owns one contiguous range of the global filtered
        # sequence (div sharding), identical to the per-node scan's range.
        node_ranges = [
            local_cache._node_row_range(int(offsets[-1]), total_slots, start, count) for start, count in nodes
        ]
        expected = (
            len(local_positions) if local_positions is not None else node_ranges[index][1] - node_ranges[index][0]
        )
        local_cache._ensure_disk_space(output.parent, expected * 8)
        with output.open("wb") as file:
            file.truncate(expected * 8)
        result = np.memmap(output, dtype="<u8", mode="r+", shape=(expected,)) if expected else np.empty(0, dtype="<u8")
        # Each sender owns a contiguous section of the global filtered sequence.
        # Its destination interval stays fixed across rounds, rather than appending
        # round-major output and accidentally changing the replay order.
        received = [0] * len(nodes)
        bases = [_overlap(0, int(offset), *node_ranges[index]) for offset in offsets[:-1]]
    moved = 0
    input_checksum = (0, 0)
    for begin in range(0, max(counts, default=0), chunk_rows):
        with _local_phase(group):
            part = values[begin : begin + chunk_rows]
            if local_positions is not None:
                # Amplification and copies may route one source row to multiple workers/nodes.
                # Send in destination-file order; scatter receives into those positions.
                start = int(offsets[index]) + begin
                pieces = [
                    part[positions[(positions >= start) & (positions < start + len(part))] - start]
                    for positions in amplified_positions
                    if positions is not None
                ]
                send_counts = [len(piece) for piece in pieces]
                packed = np.concatenate(pieces)
                targets = [
                    np.flatnonzero(
                        (local_positions >= int(offsets[sender]) + min(begin, count))
                        & (local_positions < int(offsets[sender]) + min(begin + chunk_rows, count))
                    )
                    for sender, count in enumerate(counts)
                ]
                recv_counts = [len(target) for target in targets]
            else:
                # This chunk is a contiguous span of the global sequence; each node's owned
                # range is a contiguous interval, so the destinations are ordered overlaps.
                # Rows outside every node of this group are not exchanged.
                span_start = int(offsets[index]) + begin
                send_counts = [_overlap(span_start, span_start + len(part), *node_range) for node_range in node_ranges]
                # The group's nodes are consecutive, so their ranges form one interval and the
                # chunk rows to send are one slice in destination order. Copy it: a bare view of
                # the read-only memmap makes torch.from_numpy warn about a non-writable array.
                send_begin = min(max(node_ranges[0][0] - span_start, 0), len(part))
                send_end = min(max(node_ranges[-1][1] - span_start, 0), len(part))
                packed = np.array(part[send_begin:send_end])
                recv_counts = [
                    _overlap(
                        int(offsets[sender]) + min(begin, count),
                        int(offsets[sender]) + min(begin + chunk_rows, count),
                        *node_ranges[index],
                    )
                    for sender, count in enumerate(counts)
                ]
            input_checksum = _combined_checksum([input_checksum, _checksum(packed)])
            send = torch.from_numpy(np.ascontiguousarray(packed).view(np.int64))  # [send_rows]
            recv = torch.empty(sum(recv_counts), dtype=torch.int64)  # [recv_rows]
        dist.all_to_all_single(recv, send, recv_counts, send_counts, group=group)
        with _local_phase(group):
            received_values = recv.numpy().view(np.uint64)
            cursor = 0
            for sender, count in enumerate(recv_counts):
                if local_positions is not None:
                    result[targets[sender]] = received_values[cursor : cursor + count]
                else:
                    target = bases[sender] + received[sender]
                    result[target : target + count] = received_values[cursor : cursor + count]
                received[sender] += count
                cursor += count
            moved += len(packed) - send_counts[index]
    with _local_phase(group):
        if sum(received) != expected:
            raise RuntimeError(f"Row redistribution count mismatch: {sum(received)} != {expected}")
        if isinstance(result, np.memmap):
            result.flush()
        output_checksum = _checksum(result)
    before = _combined_checksum(_gather(input_checksum, group))
    after = _combined_checksum(_gather(output_checksum, group))
    if before != after:
        raise RuntimeError(f"Row redistribution checksum mismatch: {before} != {after}")
    log.info(
        f"[LanceDistributedIndex] exchange node={index} scanned_survivors={len(values)} "
        f"sent_remote={moved} final_rows={expected} global_rows={int(offsets[-1])} "
        f"amplified={local_positions is not None} "
        f"min_rows_per_partition={local_cache._MIN_ROWS_PER_PARTITION} "
        f"count_check=PASS checksum_check=PASS group_checksum={after} "
        f"elapsed_s={time.monotonic() - started:.3f}",
        rank0_only=False,
    )
    del result
    return expected


def prepare_distributed_cache(
    dataset: Any,
    *,
    uri: str,
    options: dict[str, Any],
    nodes: list[tuple[int, int]],
    total_slots: int,
    group: dist.ProcessGroup,
    batch_size: int = 65536,
    cache_root: Path | None = None,
    exchange_rows: int = _EXCHANGE_ROWS,
) -> None:
    """Called by node representatives in identical request order, never by workers."""
    index = dist.get_rank(group)
    identity = local_cache._cache_identity(
        uri=uri,
        dataset_version=dataset.version,
        dataset_metadata=local_cache._schema_metadata_identity(dataset),
        filter_sql=options["filter_sql"],
        columns=options["columns"],
        post_filter_signature=options["post_filter_signature"],
        total_slots=total_slots,
        node_slot_start=nodes[index][0],
        node_slot_count=nodes[index][1],
        amplify_partitions=options.get("amplify_partitions", True),
        copy_small_partitions=options.get("copy_small_partitions", False),
    )
    entry = local_cache._cache_root(cache_root) / local_cache._node_name() / local_cache._identity_digest(identity)
    error = None
    try:
        entry.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        error = repr(exc)
    _check_errors(error, group)
    with ExitStack() as stack:
        with _local_phase(group):
            scratch = stack.enter_context(_scratch_directory(entry))
            # All leaders must take the same reuse/rebuild branch, even with partial hits.
            cache_hit = local_cache._read_valid_cache(entry, identity) is not None
        hits = _gather(cache_hit, group)
        if all(hits):
            log.info(f"[LanceDistributedIndex] cache_hit uri={uri} nodes={len(nodes)}", rank0_only=False)
            return
        survivors = Path(scratch) / "survivors.u64"
        started = time.monotonic()
        kept = sql_rows = raw_rows = 0
        error = None
        try:
            fragments = dataset.get_fragments()
            begin = len(fragments) * index // len(nodes)
            end = len(fragments) * (index + 1) // len(nodes)
            selected = fragments[begin:end]
            raw_rows = sum(fragment.count_rows() for fragment in selected)
            local_cache._ensure_disk_space(entry, raw_rows * 8, estimate=True)
            log.info(
                f"[LanceDistributedIndex] scan_begin uri={uri} version={dataset.version} node={index}/{len(nodes)} "
                f"fragments=[{begin},{end})/{len(fragments)} input_rows={raw_rows} "
                f"columns={options['columns']} sql_filter={options['filter_sql']!r} "
                f"post_filter={options['post_filter_signature']!r}",
                rank0_only=False,
            )
            with survivors.open("wb") as file:
                # An empty fragment list must not accidentally request a full scan.
                if selected:
                    scanner = dataset.scanner(
                        fragments=selected,
                        columns=options["columns"],
                        filter=options["filter_sql"],
                        batch_size=batch_size,
                        scan_in_order=True,
                    )
                    for batch in scanner.to_batches():
                        sql_rows += batch.num_rows
                        if batch.column("row_id").null_count:
                            raise ValueError("row_id contains nulls")
                        values = (
                            batch.column("row_id").to_numpy(zero_copy_only=False)
                            if options["post_filter"] is None
                            else options["post_filter"](batch)
                        )
                        values = np.asarray(values, dtype="<u8")
                        values.tofile(file)
                        kept += len(values)
            log.info(
                f"[LanceDistributedIndex] scan_end node={index} input_rows={raw_rows} "
                f"sql_survivors={sql_rows} final_survivors={kept} filtered_out={raw_rows - kept} "
                f"elapsed_s={time.monotonic() - started:.3f}",
                rank0_only=False,
            )
        except Exception as exc:
            error = repr(exc)
        _check_errors(error, group)
        counts = _gather(kept, group)
        if index == 0:
            log.info(f"[LanceDistributedIndex] plan uri={uri} survivor_counts={counts} global_rows={sum(counts)}")
        with _local_phase(group):
            values = np.memmap(survivors, dtype="<u8", mode="r", shape=(kept,)) if kept else np.empty(0, dtype="<u8")
        output = Path(scratch) / "row_ids.u64"
        final_rows = _redistribute(
            values,
            counts,
            nodes,
            total_slots,
            group,
            output,
            exchange_rows,
            amplify_partitions=options.get("amplify_partitions", True),
            copy_small_partitions=options.get("copy_small_partitions", False),
        )
        error = None
        try:
            with output.open("rb") as file:
                os.fsync(file.fileno())
            with local_cache._exclusive_lock(entry / "materialize.lock", _TIMEOUT.total_seconds(), "distributed index"):
                (entry / "manifest.json").unlink(missing_ok=True)
                os.replace(output, entry / "row_ids.u64")
                local_cache._write_manifest(
                    entry / "manifest.json",
                    identity=identity,
                    num_rows=final_rows,
                    global_num_rows=sum(counts),
                    data_size=final_rows * 8,
                )
                (entry / "failure.json").unlink(missing_ok=True)
            digest = hashlib.sha256()
            with (entry / "row_ids.u64").open("rb") as file:
                for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            log.info(
                f"[LanceDistributedIndex] ready uri={uri} node={index} rows={final_rows} "
                f"sha256={digest.hexdigest()} elapsed_s={time.monotonic() - started:.3f} path={entry}",
                rank0_only=False,
            )
        except Exception as exc:
            error = repr(exc)
        _check_errors(error, group)


def _sources(value: Any, workers: int = 1) -> list[tuple[Any, int]]:
    """Walk the existing Torch/WebLoader, VFM mixture and augmentation wrappers."""
    if isinstance(value, torch.utils.data.DataLoader):
        return _sources(value.dataset, max(1, value.num_workers))
    if callable(getattr(value, "row_index_scan_options", None)):
        return [(value, workers)]
    if hasattr(value, "_source"):
        return _sources(value._source, workers)
    if isinstance(getattr(value, "datasets", None), dict):
        return [source for child in value.datasets.values() for source in _sources(child, workers)]
    children = getattr(value, "_built_datasets", getattr(value, "pipeline", ()))
    return [source for child in children for source in _sources(child, workers)]


def prepare_dataloader_row_indexes(dataloaders: list[Any]) -> None:
    """Coordinate before iterators start, at the same lazy/eager boundary as before."""
    if not dist.is_initialized():
        return
    if torch.utils.data.get_worker_info() is not None:
        raise RuntimeError("Distributed row-index preparation must run in the training process")
    # The row-index cache builder reads the internal Lance object stores; the public release raises here.
    raise RuntimeError("distributed row-index preparation is not available in the public release")

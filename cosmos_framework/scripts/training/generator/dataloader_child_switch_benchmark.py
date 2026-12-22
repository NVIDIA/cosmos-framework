# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Measure training-thread stalls when a selective hybrid dataloader first draws a child.

With ``selective_child_startup``, a ``HybridJointDataLoader`` starts a child's
workers the first time that child is drawn. ``background_child_startup=False``
starts them on the consumer (training) thread inside ``next()``; ``True`` starts
them on a startup thread while training continues. This benchmark measures both
sides of that trade on every rank:

- the time each ``next()`` blocks the main thread;
- the duration of a fixed pure-Python work unit that the main thread repeats
  between fetches, in place of the training steps of one context-parallel data
  window. Units that overlap a running background start show how much worker
  startup slows a thread that holds the GIL; a real training step mostly waits
  on the GPU with the GIL released, so this bounds the slowdown from above;
- how long the hybrid's async builder takes to produce each payload, from its
  request to its publication, and how far ahead of (or behind) the consumer's
  ``next()`` it became ready.

``--window-load=idle`` sleeps between fetches instead of running work units. The
packing loop runs on a thread of the main process, so a GIL-holding main thread
can slow it; comparing the two modes separates that contention from the child
loaders' own production time.

Each rank loads the experiment config and builds ``dataloader_train`` the same
way as ``dataloader_startup_benchmark``, then fetches ``--num-fetches`` payloads,
aligning ranks at a barrier before each fetch as the training step's collectives
would. Selective startup and the background switch come from the overrides::

    srun ... python -m cosmos_framework.scripts.training.generator.dataloader_child_switch_benchmark \
        --config=cosmos_framework/configs/base/config.py \
        --experiment-module=<module> --output-json=<path> --num-fetches=24 --fetch-interval-s=120 \
        --window-load=busy -- experiment=<name> ++dataloader_train.selective_child_startup=true \
        ++dataloader_train.background_child_startup=false

Rank 0 gathers every rank's records and writes one JSON summary. Forkserver and
spawn workers import this file as ``__mp_main__``, so training imports stay
inside :func:`main`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import wait
from typing import TYPE_CHECKING, Any

from cosmos_framework.scripts.training.generator.dataloader_startup_benchmark import (
    _set_rendezvous_from_slurm,
    _summarize,
)

if TYPE_CHECKING:
    from cosmos_framework.datasets.generator.joint_dataloader import (
        HybridJointDataLoader,
        _AsyncBatchBuilder,
        _AsyncBatchBuildResult,
    )

# Packing statistics that child loaders attach to a payload, recorded per fetch when present.
_BATCH_STAT_KEYS: tuple[str, ...] = ("_num_tokens", "_num_samples", "_from_workers", "_from_buffer", "_dropped_count")
_WINDOW_LOADS: tuple[str, ...] = ("busy", "idle")


class _BuildClock:
    """Record when the hybrid's async builder is asked for each payload and when it publishes it.

    Wraps ``request_batch`` and the result queue's ``put`` on one builder
    instance, so build times come from the producer thread itself rather than
    being inferred from how long ``next()`` blocks. Both clocks are this
    process's ``time.monotonic``.
    """

    def __init__(self, builder: _AsyncBatchBuilder) -> None:
        self.requested_at: dict[int, float] = {}
        self.ready_at: dict[int, float] = {}
        request_batch = builder.request_batch
        put_result = builder._results.put

        def timed_request(sequence_id: int) -> None:
            self.requested_at[sequence_id] = time.monotonic()
            request_batch(sequence_id)

        def timed_put(item: _AsyncBatchBuildResult | None, block: bool = True, timeout: float | None = None) -> None:
            # Close publishes a None sentinel, which carries no sequence ID.
            if item is not None:
                self.ready_at[item.sequence_id] = time.monotonic()
            put_result(item, block, timeout)

        builder.request_batch = timed_request
        builder._results.put = timed_put


def _batch_stats(batch: dict[str, Any]) -> dict[str, int]:
    """Return the integer packing statistics a child loader attached to ``batch``."""
    return {key: batch[key] for key in _BATCH_STAT_KEYS if isinstance(batch.get(key), int)}


def _work_unit(iterations: int) -> float:
    """Run a fixed computation that holds the GIL throughout and return its wall time in seconds."""
    started = time.perf_counter()
    total = 0
    for value in range(iterations):
        total += value * value
    return time.perf_counter() - started


def _calibrate_work_unit(target_s: float) -> int:
    """Return the iteration count for which one work unit takes about ``target_s`` on an idle main thread."""
    iterations = 10_000
    while True:
        elapsed = min(_work_unit(iterations) for _ in range(3))
        if elapsed >= target_s / 4:
            return max(1, round(iterations * target_s / elapsed))
        iterations *= 2


def _started_children(loader: HybridJointDataLoader, prefix: str = "") -> set[str]:
    """Return the paths of non-hybrid children that have started or are starting, through nested hybrids."""
    started: set[str] = set()
    iterators = loader._child_iterators
    for index, (name, child) in enumerate(zip(loader.dataset_name_list, loader.dataloader_list, strict=True)):
        path = f"{prefix}{name}"
        if isinstance(child, type(loader)):
            started |= _started_children(child, f"{path}/")
        elif (index < len(iterators) and iterators[index] is not None) or index in loader._child_starts:
            started.add(path)
    return started


def measure_child_switches(
    loader: HybridJointDataLoader,
    iterator: Iterator[dict[str, Any]],
    *,
    num_fetches: int,
    fetch_interval_s: float,
    work_unit_iterations: int,
    barrier: Callable[[], object],
    window_load: str = "busy",
) -> dict[str, Any]:
    """Fetch ``num_fetches`` payloads, then busy the main thread or sleep for ``fetch_interval_s`` after each.

    A fetch's ``newly_started`` lists the children whose start that ``next()``
    began: the consumer reserves the next payload's child before returning.
    ``build_s`` runs from the builder's request to its publication of that
    fetch's payload; ``ready_margin_s`` is how long before the ``next()`` call
    the payload was published, negative when the consumer had to wait. Fetch 0
    was requested inside ``iter()``, before the clock was attached, so its
    ``build_s`` is absent.
    """
    if window_load not in _WINDOW_LOADS:
        raise ValueError(f"window_load must be one of {_WINDOW_LOADS}, got {window_load!r}.")
    builder = loader._async_batch_builder
    if builder is None:
        raise RuntimeError("The loader has no async batch builder; call iter() on it first.")
    clock = _BuildClock(builder)
    fetches: list[dict[str, Any]] = []
    units_idle_s: list[float] = []
    units_during_start_s: list[float] = []
    consumed: set[str] = set()
    for fetch_index in range(num_fetches):
        barrier_started = time.monotonic()
        barrier()
        barrier_s = time.monotonic() - barrier_started
        before = _started_children(loader)
        sequence_id = builder._outstanding_sequence_id
        fetch_started = time.monotonic()
        batch = next(iterator)
        next_s = time.monotonic() - fetch_started
        after = _started_children(loader)
        requested_at = None if sequence_id is None else clock.requested_at.get(sequence_id)
        ready_at = None if sequence_id is None else clock.ready_at.get(sequence_id)
        # Each hybrid level prepends the name of the child it selected, so the whole list is the payload's
        # selected-loader path, in the same form as ``newly_started``; nested leaves stay separate.
        child = "/".join(str(name) for name in batch.get("_exposure_categories", []))
        fetches.append(
            {
                "fetch": fetch_index,
                "next_s": next_s,
                "barrier_s": barrier_s,
                "child": child,
                "first_use": child not in consumed,
                "newly_started": sorted(after - before),
                "running_starts_after_next": len(loader._running_child_starts()),
                "build_s": None if requested_at is None or ready_at is None else ready_at - requested_at,
                "ready_margin_s": None if ready_at is None else fetch_started - ready_at,
                "batch_stats": _batch_stats(batch),
            }
        )
        consumed.add(child)
        del batch
        if window_load == "idle":
            time.sleep(fetch_interval_s)
            continue
        window_end = time.monotonic() + fetch_interval_s
        while time.monotonic() < window_end:
            starting = bool(loader._running_child_starts())
            elapsed = _work_unit(work_unit_iterations)
            if starting or loader._running_child_starts():
                units_during_start_s.append(elapsed)
            else:
                units_idle_s.append(elapsed)
    return {"fetches": fetches, "units_idle_s": units_idle_s, "units_during_start_s": units_during_start_s}


def summarize_ranks(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine per-rank records into per-fetch stalls and work-unit statistics.

    A stall on one rank holds every rank at the next collective, so each fetch
    is charged its slowest rank's ``next()``. Fetch 0 returns the payload that
    ``iter()`` prefetched and is reported separately.
    """
    num_fetches = len(records[0]["fetches"])
    per_fetch: list[dict[str, Any]] = []
    for fetch_index in range(num_fetches):
        rank_fetches = [record["fetches"][fetch_index] for record in records]
        slowest = max(range(len(records)), key=lambda position: rank_fetches[position]["next_s"])
        builds = [fetch["build_s"] for fetch in rank_fetches if fetch["build_s"] is not None]
        margins = [fetch["ready_margin_s"] for fetch in rank_fetches if fetch["ready_margin_s"] is not None]
        per_fetch.append(
            {
                "fetch": fetch_index,
                "max_next_s": rank_fetches[slowest]["next_s"],
                "slowest_rank": records[slowest]["rank"],
                "max_build_s": max(builds) if builds else None,
                "min_ready_margin_s": min(margins) if margins else None,
                "children": [fetch["child"] for fetch in rank_fetches],
                "newly_started": {
                    str(record["rank"]): fetch["newly_started"]
                    for record, fetch in zip(records, rank_fetches, strict=True)
                    if fetch["newly_started"]
                },
            }
        )
    steady = per_fetch[1:]
    switching = [fetch["max_next_s"] for fetch in steady if fetch["newly_started"]]
    other = [fetch["max_next_s"] for fetch in steady if not fetch["newly_started"]]
    previous_switched = [
        fetch["max_next_s"] for previous, fetch in zip(per_fetch, per_fetch[1:]) if previous["newly_started"]
    ]
    units_idle = [value for record in records for value in record["units_idle_s"]]
    units_during_start = [value for record in records for value in record["units_during_start_s"]]
    timed = [fetch for record in records for fetch in record["fetches"][1:] if fetch["build_s"] is not None]
    builds_by_child: dict[str, list[float]] = {}
    for fetch in timed:
        builds_by_child.setdefault(fetch["child"], []).append(fetch["build_s"])
    first_use = [fetch["build_s"] for fetch in timed if fetch["first_use"]]
    repeat_use = [fetch["build_s"] for fetch in timed if not fetch["first_use"]]
    return {
        "first_fetch_max_next_s": per_fetch[0]["max_next_s"],
        "total_stall_s": sum(fetch["max_next_s"] for fetch in steady),
        "fetches_starting_a_child": len(switching),
        "next_s_on_fetches_starting_a_child": _summarize(switching) if switching else None,
        "next_s_on_fetches_after_a_start": _summarize(previous_switched) if previous_switched else None,
        "next_s_on_other_fetches": _summarize(other) if other else None,
        "children_started": sorted({name for record in records for name in record["children_started"]}),
        "work_unit_idle_s": _summarize(units_idle) if units_idle else None,
        "work_unit_during_start_s": _summarize(units_during_start) if units_during_start else None,
        "work_units_idle": len(units_idle),
        "work_units_during_start": len(units_during_start),
        "builds_timed": len(timed),
        "builds_late": sum(1 for fetch in timed if fetch["ready_margin_s"] < 0),
        "build_s": _summarize([fetch["build_s"] for fetch in timed]) if timed else None,
        "build_s_first_use": _summarize(first_use) if first_use else None,
        "build_s_repeat_use": _summarize(repeat_use) if repeat_use else None,
        "build_s_by_child": {
            child: {"count": len(values), **_summarize(values)} for child, values in sorted(builds_by_child.items())
        },
        "per_fetch": per_fetch,
    }


def _compact_rank_record(record: dict[str, Any]) -> dict[str, Any]:
    """Replace a rank record's raw work-unit durations with their summaries and counts."""
    compact = {key: value for key, value in record.items() if key not in ("units_idle_s", "units_during_start_s")}
    for key in ("units_idle_s", "units_during_start_s"):
        values = record[key]
        compact[f"{key}_count"] = len(values)
        compact[f"{key}_summary"] = _summarize(values) if values else None
    return compact


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--config", required=True, help="Path to the Python config root.")
    parser.add_argument("--experiment-module", default=None, help="Import only this experiment module.")
    parser.add_argument("--num-fetches", type=int, default=24, help="Payloads to fetch after iter().")
    parser.add_argument(
        "--fetch-interval-s",
        type=float,
        default=120.0,
        help="Seconds of main-thread work between fetches, standing in for one context-parallel data window.",
    )
    parser.add_argument("--work-unit-ms", type=float, default=50.0, help="Idle duration of one timed work unit.")
    parser.add_argument(
        "--window-load",
        choices=_WINDOW_LOADS,
        default="busy",
        help="Between fetches, run GIL-holding work units (busy) or sleep (idle).",
    )
    parser.add_argument(
        "--close-wait-s", type=float, default=900.0, help="Longest wait for running child starts before closing."
    )
    parser.add_argument("--output-json", required=True, help="Rank 0 writes the gathered measurements here.")
    parser.add_argument("--label", default="", help="Free-form label stored in the summary.")
    parser.add_argument("--master-port", type=int, default=29513)
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Config overrides, e.g. experiment=<name>.")
    args = parser.parse_args()
    if args.num_fetches < 2:
        raise ValueError("--num-fetches must be at least 2")
    # load_config requires the "--" separator in front of the Hydra overrides.
    opts = args.opts if args.opts[:1] == ["--"] else ["--", *args.opts]

    _set_rendezvous_from_slurm(args.master_port)

    import torch

    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.datasets.generator.joint_dataloader import HybridJointDataLoader
    from cosmos_framework.datasets.generator.processor_cache import share_dataloader_tokenizer_configs
    from cosmos_framework.parallelism import context as distributed
    from cosmos_framework.runtime.logging import log

    # Calibrate before any loader thread or worker exists.
    work_unit_iterations = _calibrate_work_unit(args.work_unit_ms / 1000.0)
    config = load_config(args.config, opts, enable_one_logger=False, experiment_module=args.experiment_module)
    # Match train.py, which shares the dataloader text tokenizer before instantiation.
    share_dataloader_tokenizer_configs(config.dataloader_train)
    distributed.init()
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    loader = instantiate(config.dataloader_train)
    if not isinstance(loader, HybridJointDataLoader):
        raise TypeError(f"dataloader_train must be a HybridJointDataLoader, got {type(loader).__name__}.")
    if not (loader.selective_child_startup and loader.enable_async_batch_building):
        raise ValueError("The benchmark requires selective_child_startup and enable_async_batch_building.")
    # The trainer always sets the start position, including zero, before iterating.
    loader.set_start_iteration(0)

    iter_started = time.monotonic()
    iterator = iter(loader)
    iter_s = time.monotonic() - iter_started
    measured = measure_child_switches(
        loader,
        iterator,
        num_fetches=args.num_fetches,
        fetch_interval_s=args.fetch_interval_s,
        work_unit_iterations=work_unit_iterations,
        barrier=torch.distributed.barrier,
        window_load=args.window_load,
    )
    record = {
        "rank": rank,
        "host": os.uname().nodename,
        "iter_s": iter_s,
        "work_unit_iterations": work_unit_iterations,
        "children_started": sorted(_started_children(loader)),
        **measured,
    }
    log.info(f"CHILD_SWITCH_RANK {json.dumps(_compact_rank_record(record))}", rank0_only=False)

    records: list[dict[str, Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(records, record)
    if rank == 0:
        gathered = [r for r in records if r is not None]
        summary = {
            "label": args.label,
            "world_size": world_size,
            "opts": opts,
            "background_child_startup": loader.background_child_startup,
            "num_fetches": args.num_fetches,
            "fetch_interval_s": args.fetch_interval_s,
            "window_load": args.window_load,
            "work_unit_ms": args.work_unit_ms,
            "iter_s": _summarize([r["iter_s"] for r in gathered]),
            **summarize_ranks(gathered),
            "ranks": [_compact_rank_record(r) for r in gathered],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as file:
            json.dump(summary, file, indent=2)
        log.info(
            f"CHILD_SWITCH_SUMMARY background={summary['background_child_startup']} "
            f"window_load={args.window_load} "
            f"total_stall_s={summary['total_stall_s']:.1f} "
            f"fetches_starting_a_child={summary['fetches_starting_a_child']} "
            f"builds_late={summary['builds_late']}/{summary['builds_timed']} build_s={summary['build_s']} "
            f"work_unit_idle_s={summary['work_unit_idle_s']} "
            f"work_unit_during_start_s={summary['work_unit_during_start_s']} -> {args.output_json}"
        )
    torch.distributed.barrier()
    # Closing a child while its workers are still starting defers cleanup; let running starts finish first.
    running = loader._running_child_starts()
    if running:
        wait(running, timeout=args.close_wait_s)
    loader.close()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

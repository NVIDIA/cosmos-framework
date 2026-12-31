# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native generation placement through a process-shared load table."""

from __future__ import annotations

import asyncio
import multiprocessing
import tempfile
from typing import Any

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.families import Qwen36
from cosmos_framework.posttrain.roles.rollout.serving.generation_load import parse_engine_metrics
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.sharding import SharedEngineLoad


@pytest.mark.CPU
@pytest.mark.L0
def test_generation_placement_uses_fresh_gauges_and_reservations_once(monkeypatch: pytest.MonkeyPatch) -> None:
    load = SharedEngineLoad(None, num_engines=3, max_num_seqs=10)
    now = 1000
    monkeypatch.setattr(load, "_now_ms", lambda: now)
    sample = parse_engine_metrics(
        'vllm:num_requests_running{model_name="m",engine="0"} 2.0\n'
        'vllm:num_requests_waiting{engine="0"} 1\n'
        'vllm:kv_cache_usage_perc{engine="0"} 7e-1\n'
        'vllm:generation_tokens_total{engine="0"} 5\n'
        'vllm:inter_token_latency_seconds_sum{engine="0"} 1.5\n'
        'vllm:inter_token_latency_seconds_count{engine="0"} 3\n'
    )
    load.update_engine_metrics(0, sample)
    now += 2000
    following = parse_engine_metrics(
        "vllm:kv_cache_usage_perc 0.85\n"
        "vllm:num_requests_running NaN\n"
        "vllm:num_requests_waiting -1\n"
        "vllm:generation_tokens_total 25\n"
        "vllm:inter_token_latency_seconds_sum 2.5\n"
        "vllm:inter_token_latency_seconds_count 7\n"
    )
    assert following.window(sample, 2) == {"tokens_per_s": 10, "itl_s": 0.25}
    assert sample.window(following, 2) == {}
    load.update_engine_metrics(1, following)
    # Exclude engine 2 despite its spare capacity. The three observed sequences include our active call.
    idx = load.reserve_generation(healthy=[0, 1])
    assert idx == 0
    load.start_generation(idx)
    load.reserve_generation(replica=idx)
    assert [row.score for row in load.generation_snapshot()] == pytest.approx([0.5, 0.6, 0.1])
    now += 3500
    assert [row.score for row in load.generation_snapshot()] == pytest.approx([0.3, 0.6, 0.1])
    load.update_engine_metrics(1, None)
    load.finish_generation(idx, started=False)
    load.finish_generation(idx, started=True, now_idle=True)
    assert load.reserve_generation(healthy=[0, 1]) == 1
    load.finish_generation(1, started=False)
    load.release_idle(idx)
    with pytest.raises(RuntimeError, match="no healthy"):
        load.reserve_generation(healthy=[])
    with pytest.raises(RuntimeError, match="underflow"):
        load.finish_generation(idx, started=True)
    assert all(row.active == row.pending == row.idle == 0 for row in load.generation_snapshot())


def _concurrent_sessions(path: str, barrier: Any, engines: int, sessions_per_worker: int) -> None:
    async def run(load: SharedEngineLoad) -> None:
        family = object.__new__(Qwen36)
        sessions = [Session({}, family, "m") for _ in range(sessions_per_worker)]
        candidates = list(range(engines))
        barrier.wait()
        for session in sessions:
            session.reserve("first")
            session.reserve_generation("first", load, candidates)
        barrier.wait()
        barrier.wait()
        for session in sessions:
            session.start_generation("first")
            session.release_request("first")
            assert session.generation_engine_idx is not None
        barrier.wait()
        barrier.wait()
        for session in sessions:
            first = session.generation_engine_idx
            for task in ("second", "third"):
                session.reserve(task)
                assert session.reserve_generation(task, load, None) == first
                session.start_generation(task)
        barrier.wait()
        barrier.wait()
        for session in sessions:
            for task in ("third", "second", "second"):
                session.release_request(task)
            await session.seal()
            await session.release()

    with open(path, "rb+") as shared:
        asyncio.run(run(SharedEngineLoad(shared.fileno(), engines)))


@pytest.mark.CPU
@pytest.mark.L1
def test_native_session_load_is_atomic_across_proxy_workers() -> None:
    workers, engines, sessions = 8, 8, 512
    per_engine = sessions // engines
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(workers + 1, timeout=45)
    with tempfile.NamedTemporaryFile(dir="/dev/shm") as shared:
        load = SharedEngineLoad.initialize(shared.fileno(), engines)
        processes = [
            ctx.Process(target=_concurrent_sessions, args=(shared.name, barrier, engines, sessions // workers))
            for _ in range(workers)
        ]
        try:
            for process in processes:
                process.start()
            barrier.wait()
            for expected in ((per_engine, 0, 0), (0, 0, per_engine), (0, 2 * per_engine, 0)):
                barrier.wait()
                rows = load.generation_snapshot()
                assert [(r.pending, r.active, r.idle) for r in rows] == [expected] * engines
                barrier.wait()
            for process in processes:
                process.join(timeout=20)
                assert process.exitcode == 0
            assert all(row.active == row.pending == row.idle == 0 for row in load.generation_snapshot())
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)

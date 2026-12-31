# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Publication residency reaches all HTTP engines and drains failures before closing clients."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.publication import WeightPublication
from cosmos_framework.posttrain.tests.helpers.engine_control_http import EngineRequests, engine_control_http

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_residency_fanout_is_independent_of_default_executor_and_drains_http_failures() -> None:
    state = EngineRequests(count=64)
    with engine_control_http(state):
        proxy = SimpleNamespace(
            admin_token="admin",
            config=SimpleNamespace(
                tokenizer_path="model",
                tensor_parallel_size=4,
                weight_update_mode="session_drain",
                control_timeout=ServingConfig.control_timeout,
                update_timeout=ServingConfig.update_timeout,
                speculative_draft=ServingConfig.speculative_draft,
                speculative_draft_unloaded=ServingConfig.speculative_draft_unloaded,
            ),
            pool=SimpleNamespace(urls=state.urls),
        )
        with closing(WeightPublication(proxy, "private")) as publication:
            publication.phase, publication.fence = "suspended", "fence"

            async def exercise() -> None:
                # Waiting for the HTTP barrier occupies the only default worker; engine control
                # must have its own capacity. No elapsed-time threshold is used to prove concurrency.
                asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
                for action, body, fail in (
                    ("sleep", {"level": 2}, False),
                    ("wake", {"tags": ["weights"]}, False),
                    ("wake", {"tags": None}, False),
                    ("wake", {"tags": ["weights"]}, True),
                ):
                    state.entered.clear()
                    state.completed.clear()
                    state.all_entered.clear()
                    state.release.clear()
                    state.fail_replica = 0 if fail else None
                    task = asyncio.create_task(publication.residency(action, {"fence": "fence", **body}))
                    try:
                        assert await asyncio.to_thread(state.all_entered.wait, 15), "not all HTTP engines started"
                        if fail:
                            assert await asyncio.to_thread(state.failed.wait, 15)
                        assert not task.done(), "residency returned before all engines completed"
                    finally:
                        state.release.set()
                        if fail:
                            with pytest.raises(RuntimeError, match="engine wake_up failed"):
                                await task
                        else:
                            await task
                    assert state.completed == set(range(state.count))
                    assert publication.phase == ("failed" if fail else "suspended")

            asyncio.run(exercise())
        assert all(replica.engine._client.is_closed for replica in publication.replicas)
        assert all(not thread.is_alive() for thread in publication._control_executor._threads)


@pytest.mark.parametrize("failed_worker", [1, 3])
def test_thread_start_failure_drains_queued_http_commands(monkeypatch: pytest.MonkeyPatch, failed_worker: int) -> None:
    state = EngineRequests(count=4, delay_s=0.02)
    state.release.set()
    with engine_control_http(state):
        proxy = SimpleNamespace(
            admin_token="admin",
            config=SimpleNamespace(
                tokenizer_path="model",
                tensor_parallel_size=4,
                weight_update_mode="session_drain",
                control_timeout=ServingConfig.control_timeout,
                update_timeout=ServingConfig.update_timeout,
                speculative_draft=ServingConfig.speculative_draft,
                speculative_draft_unloaded=ServingConfig.speculative_draft_unloaded,
            ),
            pool=SimpleNamespace(urls=state.urls),
        )
        with closing(WeightPublication(proxy, "private")) as publication:
            publication.phase, publication.fence = "suspended", "fence"
            start = threading.Thread.start
            attempts = 0

            def fail_start(thread: threading.Thread) -> None:
                nonlocal attempts
                if thread.name.startswith("engine-control"):
                    attempts += 1
                    if attempts == failed_worker:
                        raise RuntimeError("injected thread startup failure")
                start(thread)

            monkeypatch.setattr(threading.Thread, "start", fail_start)
            with pytest.raises(RuntimeError, match="submission failed"):
                asyncio.run(publication.residency("wake", {"fence": "fence", "tags": ["weights"]}))
            assert publication.phase == "failed"
            # With no worker, no command can run. Otherwise submit queued the failing worker's
            # command too, and the surviving threads must finish it before the error returns.
            expected = set() if failed_worker == 1 else set(range(failed_worker))
            assert state.entered == state.completed == expected
            assert all(not thread.is_alive() for thread in publication._control_executor._threads)

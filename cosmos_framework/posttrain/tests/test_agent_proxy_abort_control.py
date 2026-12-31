# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Independent cancellation barriers for the proxy's vLLM engines."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.abort_control import AbortControl

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_abort_batches_preserve_both_aliases_and_survive_a_cancelled_waiter() -> None:
    async def run() -> None:
        arrived, release = asyncio.Event(), asyncio.Event()
        batches: list[list[str]] = []

        async def receive(request: httpx.Request) -> httpx.Response:
            batches.append(json.loads(request.content)["request_ids"])
            arrived.set()
            await release.wait()
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
            control = AbortControl(client, timeout=2)
            url = "http://engine"
            for ids in ((), ("",)):
                with pytest.raises(RuntimeError, match="nonempty"):
                    await control.abort(url, ids)
            dual = ("draw", "generate-tokens-draw")
            first = asyncio.create_task(control.abort(url, dual))
            second = asyncio.create_task(control.abort(url, ("session",)))
            await asyncio.wait_for(arrived.wait(), 1)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            # Another cleanup for the same draw joins the in-flight batch and observes its result.
            asyncio.get_running_loop().call_soon(release.set)
            await control.abort(url, dual)
            await second
            await control.aclose()
            assert batches == [[*dual, "session"]]
            assert control.stats["completed"] == 2 and control.stats["coalesced"] == 1

    asyncio.run(run())


def test_stalled_engine_cannot_starve_a_peer_and_close_resolves_all_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        active = 0
        saturated = asyncio.Event()

        async def receive(request: httpx.Request) -> httpx.Response:
            nonlocal active
            if request.url.host == "healthy":
                return httpx.Response(200)
            active += 1
            if active == 4:
                saturated.set()
            try:
                await asyncio.Event().wait()
            finally:
                active -= 1
            raise AssertionError("blocked transport unexpectedly returned")

        async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
            control = AbortControl(client, timeout=2)
            monkeypatch.setattr(control, "_BATCH_SIZE", 1)
            monkeypatch.setattr(control, "_MAX_QUEUED", 5)
            calls = [asyncio.create_task(control.abort("http://stalled", (str(i),))) for i in range(5)]
            await asyncio.wait_for(saturated.wait(), 1)
            assert active == 4 and control.stats["queued"] == 1
            await asyncio.wait_for(control.abort("http://healthy", ("draw",)), 1)
            await control.aclose()
            results = await asyncio.gather(*calls, return_exceptions=True)
            assert all(isinstance(result, RuntimeError) and "closed" in str(result) for result in results)
            assert active == control.stats["inflight"] == control.stats["queued"] == 0

    asyncio.run(run())


def test_abort_timeout_covers_queue_and_failed_batch_is_never_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        sent: list[list[str]] = []

        async def receive(request: httpx.Request) -> httpx.Response:
            ids = json.loads(request.content)["request_ids"]
            sent.append(ids)
            if ids == ["slow"]:
                await asyncio.Event().wait()
            return httpx.Response(503)

        async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
            control = AbortControl(client, timeout=0.05)
            monkeypatch.setattr(control, "_CONCURRENCY", 1)
            monkeypatch.setattr(control, "_BATCH_SIZE", 1)
            monkeypatch.setattr(control, "_MAX_QUEUED", 2)
            results = await asyncio.gather(
                *(control.abort("http://engine", (rid,)) for rid in ("slow", "queued", "overflow")),
                return_exceptions=True,
            )
            assert all(isinstance(result, RuntimeError) and "timed out" in str(result) for result in results[:2])
            assert "queue full" in str(results[2])
            with pytest.raises(RuntimeError, match="503"):
                await control.abort("http://engine", ("later",))
            await control.aclose()
            assert sent == [["slow"], ["later"]]
            assert control.stats["failed"] == 4 and control.stats["timeouts"] == 2

    asyncio.run(run())

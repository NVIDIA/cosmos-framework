# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Request isolation and session lifetime without allocating an Omni GPU engine."""

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from cosmos_framework.posttrain.model.omni_gateway import OmniGateway

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def runtime(generate, *, timeout: float = 1):
    engine = SimpleNamespace(generate=generate, errored=False, abort=AsyncMock(), shutdown=Mock())
    return OmniGateway(engine, timeout=timeout, replicas=2)


def output(key="actions", *, error=None):
    return SimpleNamespace(finished=True, error=error, custom_output={key: [1, 2, 3]})


@pytest.mark.parametrize("key", ["actions", "reply"])
@pytest.mark.parametrize("failure", ["output_error", "exception", "malformed"])
def test_request_failure_preserves_concurrent_and_subsequent_requests(key, failure):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        async def generate(*, prompt, **kwargs):
            if prompt["prompt"] == "bad":
                await started.wait()
                if failure == "exception":
                    raise ValueError("invalid request")
                yield output(
                    "wrong" if failure == "malformed" else key, error="bad input" if failure == "output_error" else None
                )
            else:
                started.set()
                await release.wait()
                yield output(key)

        core = runtime(generate)
        healthy = asyncio.create_task(core.generate(prompt="healthy", params=None, result_key=key))
        with pytest.raises((RuntimeError, ValueError)):
            await core.generate(prompt="bad", params=None, result_key=key)
        assert not core.failed and not healthy.done()
        core.engine.shutdown.assert_not_called()
        assert core.engine.abort.await_count == (failure == "exception")
        release.set()
        first_id, result = await healthy
        next_id, later = await core.generate(prompt="later", params=None, result_key=key)
        assert result == later == {key: [1, 2, 3]} and first_id != next_id
        await core.close()
        core.engine.shutdown.assert_called_once()

    asyncio.run(run())


@pytest.mark.parametrize("abort_fails", [False, True])
def test_timeout_closes_engine_even_when_abort_would_succeed(abort_fails):
    async def run():
        async def generate(**kwargs):
            await asyncio.Event().wait()
            yield output()

        core = runtime(generate, timeout=0.01)
        if abort_fails:
            core.engine.abort.side_effect = RuntimeError("lost worker")
        with pytest.raises(TimeoutError):
            await core.generate(prompt="request", params=None, result_key="actions")
        core.engine.abort.assert_not_awaited()
        assert core.failed
        core.engine.shutdown.assert_called_once()
        with pytest.raises(RuntimeError, match="unavailable"):
            await core.generate(prompt="later", params=None, result_key="actions")
        await core.close()
        core.engine.shutdown.assert_called_once()

    asyncio.run(run())


def test_dead_engine_fences_admission_and_closes_once():
    async def run():
        async def generate(**kwargs):
            core.engine.errored = True
            raise RuntimeError("worker died")
            yield output()

        core = runtime(generate)
        with pytest.raises(RuntimeError, match="worker died"):
            await core.generate(prompt="request", params=None, result_key="actions")
        with pytest.raises(RuntimeError, match="unavailable"):
            await core.generate(prompt="later", params=None, result_key="actions")
        await asyncio.gather(core.close(), core.close())
        core.engine.shutdown.assert_called_once()
        core.engine.abort.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("request_fails", [False, True])
def test_repeated_cancellation_holds_session_until_inference_settles(request_fails):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        lock = asyncio.Lock()

        async def generate(**kwargs):
            started.set()
            await release.wait()
            yield output(error="request failed" if request_fails else None)

        core = runtime(generate)

        async def session():
            async with lock:
                return await core.generate(prompt="request", params=None, result_key="actions")

        caller = asyncio.create_task(session())
        await started.wait()
        for _ in range(2):
            caller.cancel()
            await asyncio.sleep(0)
            assert lock.locked() and not caller.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert not lock.locked() and not core.failed and not core.pending
        core.engine.abort.assert_not_awaited()
        core.engine.shutdown.assert_not_called()
        await core.close()

    asyncio.run(run())


def test_shutdown_does_not_block_event_loop():
    async def run():
        entered, release = threading.Event(), threading.Event()

        def shutdown():
            entered.set()
            if not release.wait(2):
                raise RuntimeError("shutdown blocked the event loop")

        core = runtime(None)
        core.engine.shutdown.side_effect = shutdown
        closing = asyncio.create_task(core.close())
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            # This line cannot execute while a synchronous shutdown blocks the loop.
            assert not closing.done()
        finally:
            release.set()
        await closing
        await core.close()
        core.engine.shutdown.assert_called_once()

    asyncio.run(run())


def test_metadata_requires_all_replicas():
    core = runtime(None)
    rpc = Mock(return_value=[[{"checkpoint": "same"}], [{"checkpoint": "same"}]])
    core.engine.engine = SimpleNamespace(collective_rpc=rpc)
    assert core.collective("metadata") == [{"checkpoint": "same"}] * 2
    for bad in ([{"checkpoint": "same"}], [{"todo": True}, {}], [{"supported": False}, {}]):
        rpc.return_value = bad
        with pytest.raises(RuntimeError):
            core.collective("metadata")


@pytest.mark.parametrize("rank_zero_aggregated", [False, True])
def test_tensor_parallel_metadata_requires_every_rank_and_agreement(rank_zero_aggregated):
    metadata = {"checkpoint": "same", "action_horizon": 32}

    def reply(payload):
        return [[payload]] if rank_zero_aggregated else [payload]

    rpc = Mock(return_value=reply([dict(metadata) for _ in range(8)]))
    engine = SimpleNamespace(engine=SimpleNamespace(collective_rpc=rpc))
    core = OmniGateway(engine, timeout=1, replicas=1, gpus_per_replica=8)
    assert core.collective("metadata") == [metadata]
    for bad in ([metadata] * 7, [metadata] * 7 + [{"checkpoint": "other"}], metadata):
        rpc.return_value = reply(bad)
        with pytest.raises(RuntimeError):
            core.collective("metadata")


def test_model_adapter_uses_shared_gateway_and_preserves_payload(monkeypatch):
    from cosmos_framework.posttrain.model.vpp2.serving.omni import OmniModel

    monkeypatch.setitem(
        sys.modules, "vllm_omni.inputs.data", SimpleNamespace(OmniDiffusionSamplingParams=SimpleNamespace)
    )

    async def run():
        received = []

        async def generate(**kwargs):
            received.append(kwargs)
            yield output("actions")

        model = OmniModel.__new__(OmniModel)
        model.gateway = runtime(generate)
        request = {"action_seed": 17, "instruction": "task"}
        result = await model.predict(request)
        assert result == [1, 2, 3]
        params = received[0]["sampling_params_list"][0]
        assert params.seed == 17 and params.extra_args == {"vpp2": request}
        assert received[0]["prompt"] == {"prompt": "task"}
        assert not model.failed
        await model.close()
        assert model.failed
        model.gateway.engine.shutdown.assert_called_once()

    asyncio.run(run())

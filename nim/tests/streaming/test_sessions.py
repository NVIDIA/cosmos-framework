# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import asyncio
from types import SimpleNamespace

import pytest


class Engine:
    """An engine whose reply and cleanup can be held at explicit barriers."""

    def __init__(self, *, reply=True, cleanup=True):
        self.started = asyncio.Event()
        self.reply = asyncio.Event()
        self.cleanup = asyncio.Event()
        self.aborting = asyncio.Event()
        self.events = []
        if reply:
            self.reply.set()
        if cleanup:
            self.cleanup.set()
        self.renderer = object()
        self.model_config = SimpleNamespace(
            model="test",
            max_model_len=8192,
            multimodal_config=None,
        )

    async def generate(self, *, prompt, **kwargs):
        try:
            async for frame in prompt:
                self.started.set()
                await self.reply.wait()
                yield SimpleNamespace(
                    outputs=[SimpleNamespace(text=str(frame), token_ids=[1], finish_reason="stop")],
                    finished=False,
                )
        finally:
            self.events.append("input stopped")

    async def abort(self, request_id):
        self.aborting.set()
        await self.cleanup.wait()
        self.events.append("aborted")


def session_for(streaming, engine):
    session = streaming.session.StreamingSession(
        "test",
        engine,
        SimpleNamespace(),
        engine.renderer,
        system_prompt="caption",
        question="",
        fps=1,
    )
    session.start()
    return session


def test_frames_keep_their_replies_and_close_releases_engine(streaming):
    async def run():
        engine = Engine()
        session = session_for(streaming, engine)
        for index in range(2):
            response = await session.push_frame(f"frame {index}")
            assert (response.frame_index, response.text) == (index, f"frame {index}")
        await asyncio.gather(session.close(), session.close())
        assert session.frames_done == 2
        assert engine.events == ["input stopped", "aborted"]

    asyncio.run(run())


def test_cancelled_frame_cannot_leave_a_reply_for_the_next_frame(streaming):
    async def run():
        engine = Engine(reply=False)
        session = session_for(streaming, engine)
        pending = asyncio.create_task(session.push_frame("first"))
        await engine.started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert engine.events == ["input stopped", "aborted"]
        with pytest.raises(RuntimeError, match="closed"):
            await session.push_frame("second")

    asyncio.run(run())


def test_frame_deadline_uses_the_same_cleanup(streaming, monkeypatch):
    monkeypatch.setattr(streaming.session, "_FRAME_TIMEOUT_S", 0.01)

    async def run():
        engine = Engine(reply=False)
        session = session_for(streaming, engine)
        with pytest.raises(RuntimeError, match="timed out"):
            await session.push_frame("first")
        assert engine.events == ["input stopped", "aborted"]
        assert session._task.done()

    asyncio.run(run())


@pytest.mark.parametrize("reap", [False, True])
def test_capacity_stays_reserved_until_cleanup_finishes(streaming, reap):
    async def run():
        engine = Engine(cleanup=False)
        serving = streaming.serving.OpenAIServingStreaming(engine, max_sessions=1)
        request = streaming.protocol.SessionRequest(system_prompt="caption")
        first = await serving.create_session(request)
        session = serving.sessions[first.session_id]
        await session.push_frame("first")
        session.last_active = 0
        closing = asyncio.create_task(
            serving._reap_idle() if reap else serving.close_session(first.session_id)
        )
        await engine.aborting.wait()
        assert first.session_id in serving.sessions
        creating = asyncio.create_task(serving.create_session(request))
        await asyncio.sleep(0)
        assert not creating.done()
        engine.cleanup.set()
        await closing
        second = await creating
        assert first.session_id not in serving.sessions
        assert list(serving.sessions) == [second.session_id]
        await serving.close_session(second.session_id)
        serving._reaper_task.cancel()
        await asyncio.gather(serving._reaper_task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_cancelled_close_does_not_cancel_cleanup_or_release_capacity(streaming):
    async def run():
        engine = Engine(cleanup=False)
        serving = streaming.serving.OpenAIServingStreaming(engine)
        response = await serving.create_session(
            streaming.protocol.SessionRequest(system_prompt="caption")
        )
        session = serving.sessions[response.session_id]
        await session.push_frame("first")
        closing = asyncio.create_task(serving.close_session(response.session_id))
        await engine.aborting.wait()
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert response.session_id in serving.sessions
        assert not session._task.done()
        engine.cleanup.set()
        await session.close()
        assert response.session_id not in serving.sessions
        assert engine.events == ["input stopped", "aborted"]
        serving._reaper_task.cancel()
        await asyncio.gather(serving._reaper_task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_empty_json_schema_is_still_a_structured_output_constraint(streaming):
    config = streaming.protocol.SamplingConfig(guided_json={})
    assert streaming.serving._build_structured_outputs(config).json == {}


def test_encoder_budget_counts_the_retention_of_live_sessions(streaming):
    async def run():
        engine = Engine()
        engine.model_config.multimodal_config = SimpleNamespace(get_limit_per_prompt=lambda _: 16)
        serving = streaming.serving.OpenAIServingStreaming(engine)
        request = streaming.protocol.SessionRequest(
            system_prompt="caption", retention={"max_video_segments": 5}
        )
        first = await serving.create_session(request)
        try:
            with pytest.raises(streaming.protocol.StreamingError, match="already reserve 10 of 16"):
                await serving.create_session(request)
            await serving.close_session(first.session_id)
            second = await serving.create_session(request)
            await serving.close_session(second.session_id)
        finally:
            serving._reaper_task.cancel()
            await asyncio.gather(serving._reaper_task, return_exceptions=True)

    asyncio.run(run())

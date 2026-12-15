# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for streaming multi-session admission and configuration.

Admission is the load-bearing part of lifting the one-session cap: engine
state is per-request, so what actually bounds concurrency is the shared
encoder cache. These tests pin that arithmetic.
"""

import asyncio
import time
import types
from uuid import uuid4

import pytest

StreamingRetentionParams = pytest.importorskip(
    "vllm.v1.streaming.retention"
).StreamingRetentionParams


@pytest.fixture
def serving_mod(vllm_streaming):
    return vllm_streaming.serving


def _engine_client(*, image_limit=64, max_model_len=262144, max_position=262144):
    """A stand-in EngineClient exposing only what admission reads."""
    multimodal = types.SimpleNamespace(
        get_limit_per_prompt=lambda modality: (
            image_limit if modality == "image" else 1
        )
    )
    model_config = types.SimpleNamespace(
        model="nvidia/cosmos3-nano-reasoner",
        max_model_len=max_model_len,
        hf_text_config=types.SimpleNamespace(max_position_embeddings=max_position),
        multimodal_config=multimodal,
    )
    return types.SimpleNamespace(model_config=model_config, renderer=object())


def _make_serving(serving_mod, **kwargs):
    max_sessions = kwargs.pop("max_sessions", 4)
    return serving_mod.OpenAIServingStreaming(
        _engine_client(**kwargs), max_sessions=max_sessions
    )


def _register(serving_mod, serving, *, segments):
    """Insert a live-looking session reserving ``segments`` frames."""
    session = types.SimpleNamespace(
        sp=types.SimpleNamespace(
            extra_args={
                "streaming_retention": StreamingRetentionParams(max_video_segments=segments)
            }
        )
    )
    sid = f"sess-{uuid4()}"
    serving.sessions[sid] = session
    return sid


def _sampling(serving_mod, max_tokens=24):
    return serving_mod.SamplingConfig(max_tokens=max_tokens)


# --------------------------------------------------------------------------
# Session-count cap
# --------------------------------------------------------------------------


def test_rejects_beyond_max_sessions(serving_mod):
    serving = _make_serving(serving_mod, max_sessions=2, image_limit=1024)
    for _ in range(2):
        _register(serving_mod, serving, segments=4)

    with pytest.raises(serving_mod.StreamingError) as exc:
        serving._check_capacity(
            StreamingRetentionParams(max_video_segments=4), _sampling(serving_mod)
        )
    assert exc.value.status_code == 503
    assert "slots are in use" in exc.value.message


def test_admits_up_to_max_sessions(serving_mod):
    serving = _make_serving(serving_mod, max_sessions=3, image_limit=1024)
    retention = StreamingRetentionParams(max_video_segments=4)
    for _ in range(3):
        # Must not raise for any slot up to the cap.
        serving._check_capacity(retention, _sampling(serving_mod))
        _register(serving_mod, serving, segments=4)

    with pytest.raises(serving_mod.StreamingError):
        serving._check_capacity(retention, _sampling(serving_mod))


def test_max_sessions_must_be_positive(serving_mod):
    with pytest.raises(ValueError):
        serving_mod.OpenAIServingStreaming(_engine_client(), max_sessions=0)


# --------------------------------------------------------------------------
# Shared encoder budget
# --------------------------------------------------------------------------


def test_per_session_encoder_bound_still_applies(serving_mod):
    """One session alone may not exceed limit_mm_per_prompt."""
    serving = _make_serving(serving_mod, image_limit=32)
    with pytest.raises(serving_mod.StreamingError) as exc:
        serving._check_capacity(
            StreamingRetentionParams(max_video_segments=17), _sampling(serving_mod)
        )
    # 17 * 2 = 34 > 32
    assert "limit_mm_per_prompt['image'] >= 34" in exc.value.message


def test_aggregate_check_reduces_to_per_session_when_idle(serving_mod):
    serving = _make_serving(serving_mod, image_limit=32)
    # 16 * 2 == 32, exactly at budget, must be admitted.
    serving._check_capacity(
        StreamingRetentionParams(max_video_segments=16), _sampling(serving_mod)
    )


# --------------------------------------------------------------------------
# Engine-relative bounds (inherited, must survive the multi-session change)
# --------------------------------------------------------------------------


def test_rejects_disabled_reprefill(serving_mod):
    serving = _make_serving(serving_mod)
    with pytest.raises(serving_mod.StreamingError) as exc:
        serving._check_capacity(
            StreamingRetentionParams(reprefill_threshold=1.0), _sampling(serving_mod)
        )
    assert "reprefill_threshold" in exc.value.message


def test_rejects_retention_exceeding_context_window(serving_mod):
    serving = _make_serving(serving_mod, max_model_len=8192, max_position=262144)
    with pytest.raises(serving_mod.StreamingError) as exc:
        serving._check_capacity(
            StreamingRetentionParams(max_session_tokens=8192), _sampling(serving_mod)
        )
    assert "max_model_len" in exc.value.message


def test_rejects_retention_above_reprefill_trigger(serving_mod):
    """Retained tokens at/above the trigger would re-prefill forever."""
    serving = _make_serving(serving_mod, max_model_len=262144, max_position=4096)
    with pytest.raises(serving_mod.StreamingError) as exc:
        serving._check_capacity(
            StreamingRetentionParams(max_session_tokens=4000, reprefill_threshold=0.7),
            _sampling(serving_mod),
        )
    assert "re-prefill would re-trigger immediately" in exc.value.message


# --------------------------------------------------------------------------
# Requested model
# --------------------------------------------------------------------------


def _session_request(serving_mod, **kwargs):
    return serving_mod.SessionRequest(system_prompt="describe the scene", **kwargs)


async def _create(serving, req):
    return await serving.create_session(req)


def test_create_rejects_a_model_the_server_does_not_serve(serving_mod):
    """The server serves exactly one model; silently captioning with a different one
    than the client named would be worse than refusing."""
    serving = _make_serving(serving_mod)
    req = _session_request(serving_mod, model="openai/gpt-4o")

    with pytest.raises(serving_mod.StreamingError) as excinfo:
        asyncio.run(_create(serving, req))

    assert excinfo.value.status_code == 404
    assert "openai/gpt-4o" in excinfo.value.message


# --------------------------------------------------------------------------
# Idle reaper
# --------------------------------------------------------------------------


def _reapable(serving, sid, *, idle_for, inflight):
    """Register a session that has been quiet for ``idle_for`` seconds."""
    session = types.SimpleNamespace(
        _closed=False,
        _task=None,
        _inflight=inflight,
        last_active=time.monotonic() - idle_for,
        idle_timeout_s=None,
        session_id=sid,
        close=_noop_close,
        sp=types.SimpleNamespace(extra_args={}),
    )
    serving.sessions[sid] = session
    return session


async def _noop_close():
    return None


def test_reaper_collects_an_idle_session(serving_mod):
    serving = _make_serving(serving_mod)
    serving.idle_timeout_s = 10.0
    _reapable(serving, "idle", idle_for=60.0, inflight=False)

    asyncio.run(serving._reap_idle())

    assert "idle" not in serving.sessions


def test_reaper_spares_a_session_with_a_frame_in_flight(serving_mod):
    """`last_active` is stamped when a frame is submitted, so a generation
    slower than idle_timeout_s looks identical to an abandoned socket. Work in
    progress is not idleness."""
    serving = _make_serving(serving_mod)
    serving.idle_timeout_s = 10.0
    _reapable(serving, "busy", idle_for=60.0, inflight=True)

    asyncio.run(serving._reap_idle())

    assert "busy" in serving.sessions, "reaped a session mid-generation"


# --------------------------------------------------------------------------
# Close ordering
# --------------------------------------------------------------------------


def _slow_close_session(serving, sid, *, observed, started, released, boom=None):
    """A session whose close() blocks, so the registry can be inspected while
    engine teardown is still in flight."""

    class _SlowSession:
        frames_done = 3

        def __init__(self):
            self.sp = types.SimpleNamespace(extra_args={})

        async def close(self_inner):
            observed["occupied_during_close"] = sid in serving.sessions
            started.set()
            await released.wait()
            if boom is not None:
                raise boom

    serving.sessions[sid] = _SlowSession()



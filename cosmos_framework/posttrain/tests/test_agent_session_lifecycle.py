# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Session hand-over boundaries using the production generation and trajectory API."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import weakref
from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from harbor.models.trajectories.trajectory import Trajectory

from cosmos_framework.posttrain.roles.rollout.serving import tq_export
from cosmos_framework.posttrain.roles.rollout.serving.auth import authorize
from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.tests.helpers.agent_session import REPLY, record_generation
from cosmos_framework.posttrain.tests.helpers.agent_trace import ALL_PARTS, store_trajectory, validate_trace
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes
from cosmos_framework.posttrain.tests.helpers.trajectory_handover import handover_session

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _admin_client(session: Session, tmp_path: Path) -> httpx.AsyncClient:
    config = ServingConfig(
        model="wire-input",
        revision="r",
        router_url="http://router.invalid",
        worker_urls=("http://engine.invalid",),
        output_dir=str(tmp_path),
        admin_token_file=str(tmp_path / "admin"),
    )
    app = create_app(config)
    app.state.proxy = SimpleNamespace(sessions={session.id: session}, authorize_admin=partial(authorize, token="admin"))
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://proxy", headers={"Authorization": "Bearer admin"}
    )


@pytest.mark.parametrize(("action", "state"), [("seal", "SEALED"), ("abort", "ABORTED"), ("release", "RELEASED")])
def test_session_action_drains_the_post_before_responding(tmp_path: Path, action: str, state: str) -> None:
    session = handover_session({"task_id": "handover"})
    record_generation(session)

    async def run() -> None:
        drained = False

        async def body() -> AsyncIterator[bytes]:
            nonlocal drained
            yield b"{"
            yield b"}"
            drained = True

        async with _admin_client(session, tmp_path) as client:
            response = await client.post(
                f"/admin/sessions/{session.id}/{action}",
                content=body(),
                headers={"Connection": "close"},
            )
            assert response.raise_for_status().json()["state"] == state
            assert drained, "closing the socket with unread POST bytes can reset the response"

    asyncio.run(run())


@pytest.mark.parametrize("case", ["single", "multiple", "aborted"])
def test_tq_receipt_preserves_version_counts_over_http(tmp_path: Path, case: str) -> None:
    """Exercise FastAPI's response validation on both the first handover and the cached retry."""
    session = handover_session({"purpose": "training", "tq_collection": "u1-c0", "weight_version": 0})

    async def run() -> None:
        if case == "aborted":
            await session.abort()
            expected = []
        else:
            if case == "multiple":
                chunk = record_generation(
                    session,
                    spans=lambda _, n: [
                        {"weight_version": 0, "start": 0, "end": 1},
                        {"weight_version": 1, "start": 1, "end": n},
                    ],
                )
            else:
                chunk = record_generation(session)
            count = len(chunk["choices"][0]["token_ids"])
            expected = [[0, 1], [1, count - 1]] if case == "multiple" else [[0, count]]
            await session.seal()

        async with _admin_client(session, tmp_path) as client:
            url = f"/admin/sessions/{session.id}/tq-trajectory"
            with patch.object(tq_export, "publish", return_value="sp://test/u1-c0/row/0:episode") as publish:
                first = await client.post(url, json={"parts": ["rl"]})
                receipt = first.raise_for_status().json()
                assert receipt["trace_summary"]["version_token_counts"] == expected
                retry = await client.post(url, json={"parts": ["rl"]})
                assert retry.raise_for_status().json() == receipt
                publish.assert_called_once()

    asyncio.run(run())


def test_session_hands_over_selected_parts_and_releases(tmp_path: Path) -> None:
    session = Session({"task_id": "hand-over"}, QwenBytes((0,)), "wire-input")
    chunk = record_generation(session)
    output = chunk["choices"][0]["token_ids"]
    assert session.summary()["received_output_tokens"] == len(output)

    async def run() -> None:
        with pytest.raises(ValueError, match="only a sealed or aborted session publishes"):
            await anext(session.trajectory(()))
        await session.seal()
        full = await store_trajectory(session, ALL_PARTS, tmp_path / "full")
        trace, _ = validate_trace(full)
        request = trace["requests"][0]
        assert "prompt_token_ids" not in request and request["prompt_tokens"] == len(chunk["prompt_token_ids"])
        captured = (full / "requests" / request["request_id"] / "chunks.jsonl").read_text()
        assert [json.loads(line) for line in captured.splitlines()] == [chunk]
        assert (
            trace["complete"] and json.loads((full / "atif.json").read_text())["extra"]["unresolved_tool_calls"] == []
        )
        # A caller selecting only segments receives no per-request inputs, wire chunks or ATIF.
        slim = await store_trajectory(session, ("segments",), tmp_path / "slim")
        assert sorted(p.relative_to(slim).as_posix() for p in slim.rglob("*") if p.is_file()) == [
            "segments/000000.json",
            "trace.json",
        ]
        assert json.loads((slim / "trace.json").read_text()) == trace
        before = session.summary()
        await session.release()
        after = session.summary()
        assert after["state"] == "RELEASED"
        assert {key: value for key, value in after.items() if key != "state"} == {
            key: value for key, value in before.items() if key != "state"
        }
        assert after["generated_tokens"] == after["action_tokens"] == len(output) and after["complete"]
        assert after["request_outcomes"][0]["wire_bytes"] == len(json.dumps(chunk, separators=(",", ":"))) + 1
        assert not session.requests and not session.segments and not session.inputs and not session.chunks
        assert not session.events and not session.tito.snapshots
        with pytest.raises(ValueError, match="RELEASED"):
            await anext(session.trajectory(()))
        with pytest.raises(ValueError, match="released"):
            await session.update_events([{"step_id": 1, "source": "system", "message": "late"}])

    asyncio.run(run())


def test_session_atif_holds_a_lone_surrogate_as_a_replacement_character(tmp_path: Path) -> None:
    session = Session({"task_id": "surrogate"}, QwenBytes((0,)), "wire-input")
    # The model emitted half of a surrogate pair in its tool-call arguments; the parsed reply keeps it.
    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "grep \\udf3c"}'}}
    record_generation(session, reply={**REPLY, "tool_calls": [call]})

    async def run() -> None:
        await session.seal()
        stored = await store_trajectory(session, ("atif",), tmp_path / "stored")
        atif = Trajectory.model_validate_json((stored / "atif.json").read_text())
        (step,) = [step for step in atif.steps if step.tool_calls]
        assert step.tool_calls[0].arguments == {"command": "grep \ufffd"}
        await session.release()

    asyncio.run(run())


def test_session_trajectory_failure_retains_evidence_for_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving import sessions

    session = Session({"task_id": "failed-hand-over"}, QwenBytes((0,)), "wire-input")
    record_generation(session)
    snapshot = weakref.ref(session.tito.snapshots[-1])
    buffer = next(iter(session.chunks.values()))
    original = sessions._segment_bytes

    def fail_segment(*arguments: object) -> bytes:
        raise OSError("injected serialization failure")

    async def run() -> None:
        await session.seal()
        monkeypatch.setattr(sessions, "_segment_bytes", fail_segment)
        retained = None
        try:
            await store_trajectory(session, ALL_PARTS, tmp_path / "failed")
        except OSError as error:
            retained = error
        assert retained is not None and buffer and snapshot() is not None
        monkeypatch.setattr(sessions, "_segment_bytes", original)
        validate_trace(await store_trajectory(session, ALL_PARTS, tmp_path / "retry"))
        await session.release()
        gc.collect()
        assert retained is not None and snapshot() is None and not buffer

    asyncio.run(run())


def test_session_trajectory_events_follow_the_aborted_evidence(tmp_path: Path) -> None:
    session = Session({"task_id": "aborted"}, QwenBytes((0,)), "wire-input")
    record_generation(session, error="cancelled after received output")

    async def run() -> None:
        # The failed generation leaves the session open for a retry; finalization aborts a session
        # whose verifier never ran, as here.
        assert session.state == "OPEN" and not session.segments
        await session.abort()
        assert session.state == "ABORTED"
        first, _ = validate_trace(await store_trajectory(session, ALL_PARTS, tmp_path / "first"), completed=False)
        failed = first["requests"][0]
        assert failed["status"] == "failed" and failed["output_token_ids"] and not failed["segment_recorded"]
        assert first["segments"] == [] and not first["complete"] and first["events"] == []
        event = {"step_id": 1, "source": "system", "message": "verifier started"}
        await session.update_events([event])
        # A publication retried after a crash resubmits the same complete trajectory.
        await session.update_events([event])
        second, _ = validate_trace(await store_trajectory(session, ALL_PARTS, tmp_path / "second"), completed=False)
        assert second["events"] == [event] and not second["complete"]
        await session.release()
        assert session.summary()["request_outcomes"][0]["status"] == "failed"

    asyncio.run(run())


def test_session_trajectory_serializes_only_its_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving import sessions

    session = Session({"task_id": "slow-hand-over"}, QwenBytes((0,)), "wire-input")
    other = Session({"task_id": "independent-session"}, QwenBytes((0,)), "wire-input")
    record_generation(session)
    started, proceed = threading.Event(), threading.Event()
    original = sessions._segment_bytes

    def delayed_segment(key: str, *arguments: object) -> bytes:
        if key in session.segments and not proceed.is_set():
            started.set()
            assert proceed.wait(10), "test failed to release the serialization worker"
        return original(key, *arguments)

    async def run() -> None:
        await session.seal()
        monkeypatch.setattr(sessions, "_segment_bytes", delayed_segment)
        # A caller that disconnects mid-stream cancels its consumer.
        stream = asyncio.create_task(store_trajectory(session, ("segments",), tmp_path / "cancelled"))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            stream.cancel()
            events = asyncio.create_task(session.update_events([{"step_id": 1, "source": "system", "message": "x"}]))
            release = asyncio.create_task(session.release())
            record_generation(other)
            await other.seal()
            validate_trace(await asyncio.wait_for(store_trajectory(other, ALL_PARTS, tmp_path / "other"), 5))
            await asyncio.sleep(0.1)
            assert not events.done() and not release.done()
            assert session.chunks and session.requests
        finally:
            proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await stream
        await events
        await release
        assert session.state == "RELEASED" and not session.chunks
        assert not (tmp_path / "cancelled").exists()
        await other.release()

    asyncio.run(run())

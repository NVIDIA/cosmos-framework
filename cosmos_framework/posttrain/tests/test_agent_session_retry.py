# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A failed generation leaves the session open for the client's own retry, as vLLM would.

Agents retry a failed LLM call from the same history. The failed attempt owns no segment, so
segments never hold a partial generation, and the retry continues the parent's segment; once the
retry completed, the failed attempt is superseded and only its mark remains. A generation the proxy
refused (the model's own invalid output) stays a failure. A retry of a reply already recorded is
answered with that reply, less the parts the retry already holds. A retry holding the first parts of
a failed generation's reply supersedes it. Only Engine evidence that contradicts the submission
still ends the session.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch
from uuid import uuid4

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import tq_export
from cosmos_framework.posttrain.roles.rollout.serving.media import RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest, normalize_request
from cosmos_framework.posttrain.roles.rollout.serving.sessions import EvidenceError, Session, reply_parts, same_request
from cosmos_framework.posttrain.roles.rollout.serving.tito import PreparedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.types import DIRECT_AGENT, SINGLE_TURN_AGENT, JsonObject
from cosmos_framework.posttrain.tests.helpers.agent_session import admitted_spans
from cosmos_framework.posttrain.tests.helpers.agent_trace import (
    ALL_PARTS,
    store_trajectory,
    validate_trace,
)
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes
from cosmos_framework.posttrain.tests.helpers.trajectory_handover import handover_session

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

END = tuple(b"<|im_end|>\n")
TASK = {"messages": [{"role": "user", "content": "List the files."}]}
FIRST_REPLY = {"role": "assistant", "content": "ls", "reasoning": "plan"}
FIRST_OUTPUT = tuple(b"<think>plan</think>ls<|im_end|>")
FOLLOW = {"messages": [*TASK["messages"], FIRST_REPLY, {"role": "tool", "tool_call_id": "call-1", "content": "a.txt"}]}
PARTIAL = tuple(b"<think>half")
RETRY_REPLY = {"role": "assistant", "content": "cat a.txt", "reasoning": "read"}
RETRY_OUTPUT = tuple(b"<think>read</think>cat a.txt<|im_end|>")
# What a client cut off after the first reply's reasoning item re-sends: the task and that reasoning.
HELD = {"messages": [*TASK["messages"], {"role": "assistant", "reasoning": "plan"}]}


async def _render(client: object, chat: dict) -> RenderedPrompt:
    """Byte-level template that keeps every turn's reasoning, so a tool result continues raw tokens."""
    text = ""
    for message in chat["messages"]:
        body = message.get("content") or ""
        if message["role"] == "assistant":
            body = f"<think>{message.get('reasoning') or ''}</think>{body}"
        text += f"<|im_start|>{message['role']}\n{body}<|im_end|>\n"
    if chat.get("add_generation_prompt", True):
        text += "<|im_start|>assistant\n"
    return RenderedPrompt(tuple(text.encode()), None, {}, ())


def _request(chat: dict, origin: dict | None = None) -> NormalizedRequest:
    return NormalizedRequest("chat", chat, False, (), origin=origin)


def _chunk(prepared: PreparedPrompt, output: tuple[int, ...], finished: bool, worker: str = "engine-0") -> dict:
    return {
        "request_id": "generate-tokens-" + prepared.request_id,
        "worker_id": worker,
        "prompt_token_ids": list(prepared.token_ids),
        "choices": [
            {
                "index": 0,
                "text": bytes(output).decode(),
                "token_ids": list(output),
                "logprobs": {"content": [{"token": f"token_id:{token}", "logprob": -0.5} for token in output]},
                "finish_reason": "stop" if finished else None,
            }
        ],
    }


def _generate(
    session: Session,
    prepared: PreparedPrompt,
    output: tuple[int, ...],
    reply: dict,
    error: str | None = None,
    *,
    refused: bool = False,
    finish_reason: str = "stop",
    origin: dict | None = None,
) -> None:
    """The proxy's reserve/begin/chunk/finish sequence for one generation."""
    task = uuid4().hex
    session.reserve(task)
    try:
        request = _request(prepared.chat, origin=origin)
        session.begin(prepared, prepared.chat, request)
        session.chunk(prepared.request_id, _chunk(prepared, output, finished=error is None))
        session.finish(
            prepared,
            list(output),
            [-0.5] * len(output),
            reply,
            uuid4().hex,
            None if error else finish_reason,
            error,
            refused=refused,
            weight_version_spans=admitted_spans(session, len(output)),
            # The client stream the proxy keeps for a replay: its request, reply and one item per reply part.
            stream=SimpleNamespace(
                request=request, message=reply, items=reply_parts(reply), recovered_tool_error=False
            ),
        )
    finally:
        session.release_request(task)


async def _store(session: Session, directory: Path) -> tuple[dict, dict]:
    await session.seal()
    stored = await store_trajectory(session, ALL_PARTS, directory)
    return validate_trace(stored, completed=False)


def test_failed_continuation_owns_no_segment_and_the_retry_supersedes_it(tmp_path: Path) -> None:
    async def run() -> None:
        session = Session({"task_id": "retry"}, QwenBytes(END), "served")
        first = await session.tito.prepare(None, TASK)
        _generate(session, first, FIRST_OUTPUT, FIRST_REPLY)
        failed = await session.tito.prepare(None, FOLLOW)
        assert failed.reason == "append"
        _generate(session, failed, PARTIAL, {"role": "assistant", "content": ""}, "ReadError: connection lost")
        # The partial output reached neither the segment nor TITO, and generation is still accepted.
        assert session.state == "OPEN"
        segment = session.segments[first.segment_id]
        assert segment["requests"] == [first.request_id]
        assert segment["token_ids"] == list(first.token_ids + FIRST_OUTPUT)
        retry = await session.tito.prepare(None, FOLLOW)
        assert (retry.reason, retry.parent_request_id, retry.segment_id) == (
            "append",
            first.request_id,
            first.segment_id,
        )
        assert retry.token_ids == failed.token_ids
        _generate(session, retry, RETRY_OUTPUT, RETRY_REPLY)
        trace, segments = await _store(session, tmp_path / "trajectory")
        (only,) = segments.values()
        assert only["requests"] == [first.request_id, retry.request_id]
        assert sum(only["loss_mask"]) == len(FIRST_OUTPUT) + len(RETRY_OUTPUT)
        attempt = next(record for record in trace["requests"] if record["request_id"] == failed.request_id)
        # The attempt the retry replaced keeps only its mark: no tokens, reply or exported request.
        assert attempt == {
            "request_id": failed.request_id,
            "status": "superseded",
            "superseded_by": retry.request_id,
            "started_at": attempt["started_at"],
            "completed_at": attempt["completed_at"],
            "error": "ReadError: connection lost",
        }
        assert not (tmp_path / "trajectory" / "requests" / failed.request_id).exists()
        assert trace["complete"]
        summary = session.summary()
        assert summary["generated_tokens"] == len(FIRST_OUTPUT) + len(RETRY_OUTPUT)
        assert summary["requests"] == 3  # The superseded attempt was a model call.

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_failed_first_generation_retries_as_initial(tmp_path: Path) -> None:
    async def run() -> None:
        session = Session({"task_id": "first-retry"}, QwenBytes(END), "served")
        failed = await session.tito.prepare(None, TASK)
        _generate(session, failed, PARTIAL, {"role": "assistant", "content": ""}, "RemoteProtocolError: closed")
        retry = await session.tito.prepare(None, TASK)
        assert (retry.reason, retry.parent_request_id) == ("initial", None) and retry.segment_id != failed.segment_id
        _generate(session, retry, FIRST_OUTPUT, FIRST_REPLY)
        trace, segments = await _store(session, tmp_path / "trajectory")
        assert list(segments) == [retry.segment_id] and segments[retry.segment_id]["requests"] == [retry.request_id]
        assert [record["status"] for record in trace["requests"]] == ["superseded", "completed"]
        assert trace["requests"][1]["split_reason"] == "initial" and trace["complete"]

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_a_refused_generation_stays_a_failure_after_its_retry(tmp_path: Path) -> None:
    async def run() -> None:
        session = Session({"task_id": "refused"}, QwenBytes(END), "served")
        refused = await session.tito.prepare(None, TASK)
        _generate(session, refused, PARTIAL, {"role": "assistant", "content": ""}, "undeclared tool", refused=True)
        retry = await session.tito.prepare(None, TASK)
        _generate(session, retry, FIRST_OUTPUT, FIRST_REPLY)
        trace, _ = await _store(session, tmp_path / "trajectory")
        kept = trace["requests"][0]
        assert (kept["status"], kept["refused"], kept["output_token_ids"]) == ("failed", True, list(PARTIAL))
        assert not trace["complete"]

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_an_identical_request_for_a_recorded_reply_is_replayed(tmp_path: Path) -> None:
    async def run() -> None:
        session = Session({"task_id": "replay"}, QwenBytes(END), "served")
        first = await session.tito.prepare(None, TASK)
        _generate(session, first, FIRST_OUTPUT, FIRST_REPLY)
        # A retry of FOLLOW whose own generation failed, then a request for the recorded first reply.
        assert session.replay_source(_request(TASK)) == (first.request_id, 0)
        assert session.replay_source(_request(FOLLOW)) is None
        failed = await session.tito.prepare(None, TASK)
        _generate(session, failed, PARTIAL, {"role": "assistant", "content": ""}, "ReadError: lost")
        replay = session.replayed(first.request_id, _request(TASK))
        # Extending the reply ends its replay: the next turn appends, as after the original.
        follow = await session.tito.prepare(None, FOLLOW)
        assert (follow.reason, follow.segment_id) == ("append", first.segment_id)
        _generate(session, follow, RETRY_OUTPUT, RETRY_REPLY)
        assert session.replay_source(_request(TASK)) is None
        trace, segments = await _store(session, tmp_path / "trajectory")
        records = {record["request_id"]: record for record in trace["requests"]}
        assert records[replay]["status"] == "replayed" and records[replay]["replay_of"] == first.request_id
        assert records[failed.request_id]["status"] == "superseded"
        assert records[failed.request_id]["superseded_by"] == replay
        assert len(segments) == 1 and trace["complete"]
        assert session.summary()["requests"] == 3  # A replay generates nothing.

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_a_truncated_reply_is_never_replayed() -> None:
    async def run() -> None:
        session = Session({"task_id": "length"}, QwenBytes(END), "served")
        first = await session.tito.prepare(None, TASK)
        _generate(session, first, FIRST_OUTPUT, FIRST_REPLY, finish_reason="length")
        assert session.replay_source(_request(TASK)) is None

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_a_request_waits_for_the_reply_whose_last_event_was_sent() -> None:
    async def run() -> None:
        session = Session({"task_id": "delivery"}, QwenBytes(END), "served")
        prepared = await session.tito.prepare(None, TASK)
        session.reserve("task")
        session.begin(prepared, prepared.chat, _request(prepared.chat))
        session.chunk(prepared.request_id, _chunk(prepared, FIRST_OUTPUT, finished=True))
        spans = admitted_spans(session, len(FIRST_OUTPUT))
        session.check(prepared, list(FIRST_OUTPUT), [-0.5] * len(FIRST_OUTPUT), weight_version_spans=spans)
        session.delivering.add(prepared.request_id)
        waiting = asyncio.create_task(session.delivered())
        await asyncio.sleep(0.05)
        assert not waiting.done()
        session.finish(
            prepared,
            list(FIRST_OUTPUT),
            [-0.5] * len(FIRST_OUTPUT),
            FIRST_REPLY,
            "r",
            "stop",
            weight_version_spans=spans,
        )
        await asyncio.wait_for(waiting, 1)
        assert session.tito.response("r").request_id == prepared.request_id
        session.release_request("task")

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_contradicting_engine_evidence_still_ends_the_session() -> None:
    async def run() -> None:
        session = Session({"task_id": "evidence"}, QwenBytes(END), "served")
        prepared = await session.tito.prepare(None, TASK)
        session.reserve("task")
        session.begin(prepared, prepared.chat, _request(prepared.chat))
        session.chunk(prepared.request_id, _chunk(prepared, PARTIAL, finished=False))
        with pytest.raises(EvidenceError, match="changed its Engine worker") as caught:
            session.chunk(prepared.request_id, _chunk(prepared, PARTIAL, finished=False, worker="engine-1"))
        # The proxy ends the session exactly for EvidenceError.
        session.finish(
            prepared,
            list(PARTIAL),
            [-0.5] * len(PARTIAL),
            {},
            "r",
            None,
            str(caught.value),
            abort_session=True,
            weight_version_spans=admitted_spans(session, len(PARTIAL)),
        )
        session.release_request("task")
        assert session.state == "ABORTED" and not session.segments
        with pytest.raises(ValueError, match="new generation is refused"):
            session.reserve("next")

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_a_retry_holding_part_of_a_recorded_reply_is_replayed_the_rest(tmp_path: Path) -> None:
    async def run() -> None:
        session = Session({"task_id": "held"}, QwenBytes(END), "served")
        first = await session.tito.prepare(None, TASK)
        _generate(session, first, FIRST_OUTPUT, FIRST_REPLY)
        # The reply's parts are its reasoning, then its text: the retry holds the first.
        assert session.replay_source(_request(HELD)) == (first.request_id, 1)
        other = {"messages": [*TASK["messages"], {"role": "assistant", "reasoning": "another plan"}]}
        whole = {"messages": [*TASK["messages"], FIRST_REPLY]}
        assert session.replay_source(_request(other)) is None and session.replay_source(_request(whole)) is None
        replay = session.replayed(first.request_id, _request(HELD))
        # With the rest replayed, the client's next turn holds the whole reply and appends.
        follow = await session.tito.prepare(None, FOLLOW)
        assert (follow.reason, follow.segment_id) == ("append", first.segment_id)
        _generate(session, follow, RETRY_OUTPUT, RETRY_REPLY)
        trace, segments = await _store(session, tmp_path / "trajectory")
        records = {record["request_id"]: record for record in trace["requests"]}
        assert (records[replay]["status"], records[replay]["replay_of"]) == ("replayed", first.request_id)
        assert len(segments) == 1 and trace["complete"] and session.summary()["requests"] == 2

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_a_retry_holding_part_of_a_failed_reply_supersedes_it(tmp_path: Path) -> None:
    async def run() -> None:
        session = Session({"task_id": "held-failed"}, QwenBytes(END), "served")
        # The generation failed while its terminal events were sent, after the client had its reasoning.
        failed = await session.tito.prepare(None, TASK)
        _generate(session, failed, FIRST_OUTPUT, FIRST_REPLY, "ClientDisconnect: terminal events lost")
        retry = await session.tito.prepare(None, HELD)
        _generate(session, retry, tuple(b"ls<|im_end|>"), {"role": "assistant", "content": "ls"})
        trace, segments = await _store(session, tmp_path / "trajectory")
        statuses = {record["request_id"]: record["status"] for record in trace["requests"]}
        assert statuses == {failed.request_id: "superseded", retry.request_id: "completed"}
        assert list(segments) == [retry.segment_id] and trace["complete"]
        # A retry holding something the reply did not say is no retry: the failure stays.
        other = Session({"task_id": "held-other"}, QwenBytes(END), "served")
        lost = await other.tito.prepare(None, TASK)
        _generate(other, lost, FIRST_OUTPUT, FIRST_REPLY, "ClientDisconnect: terminal events lost")
        unrelated = await other.tito.prepare(
            None, {"messages": [*TASK["messages"], {"role": "assistant", "reasoning": "another plan"}]}
        )
        _generate(other, unrelated, tuple(b"ls<|im_end|>"), {"role": "assistant", "content": "ls"})
        assert other.requests[lost.request_id]["status"] == "failed"

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_native_origin_is_extracted_without_entering_the_prompt() -> None:
    anthropic_body = {"model": "served", "max_tokens": 32, "messages": [{"role": "user", "content": "Inspect repo."}]}
    plain_anthropic = normalize_request("anthropic", anthropic_body)
    main_anthropic = normalize_request("anthropic", anthropic_body, headers={"X-Claude-Code-Session-Id": "cc-root-1"})
    delegated_anthropic = normalize_request(
        "anthropic",
        anthropic_body,
        headers={"X-Claude-Code-Session-Id": "cc-root-1", "x-claude-code-agent-id": "agent-sub-7"},
    )
    assert plain_anthropic.origin is None
    assert main_anthropic.origin == {"kind": "claude-code", "session_id": "cc-root-1"}
    assert delegated_anthropic.origin == {
        "kind": "claude-code",
        "session_id": "cc-root-1",
        "agent_id": "agent-sub-7",
    }
    assert plain_anthropic.chat == main_anthropic.chat == delegated_anthropic.chat

    responses_base = {"model": "served", "input": "Inspect repo."}
    plain_responses = normalize_request("responses", responses_base)
    codex_root = normalize_request(
        "responses",
        {
            **responses_base,
            "client_metadata": {
                "thread_id": "t-root",
                "x-codex-turn-metadata": '{"thread_id":"t-root","request_kind":"turn"}',
            },
        },
    )
    codex_sub = normalize_request(
        "responses",
        {
            **responses_base,
            "client_metadata": {
                "thread_id": "t-child",
                "x-codex-parent-thread-id": "t-root",
                "x-openai-subagent": "collab_spawn",
                "x-codex-turn-metadata": '{"thread_id":"t-child","parent_thread_id":"t-root","subagent_kind":"thread_spawn"}',
            },
        },
    )
    assert plain_responses.origin is None
    assert codex_root.origin == {"kind": "codex", "thread_id": "t-root", "request_kind": "turn"}
    assert codex_sub.origin == {
        "kind": "codex",
        "thread_id": "t-child",
        "parent_thread_id": "t-root",
        "subagent": "thread_spawn",
    }
    assert plain_responses.chat == codex_root.chat == codex_sub.chat


def test_empty_caller_metadata_matches_an_unattributed_retry() -> None:
    body: JsonObject = {"model": "served", "input": "Inspect repo."}
    original = normalize_request("responses", body)
    empty: list[JsonObject] = [
        {"x-codex-turn-metadata": None},
        {"x-codex-turn-metadata": "{}"},
        {"x-codex-turn-metadata": '{"model":"m"}'},
        {"x-codex-turn-metadata": "  "},
        {"thread_id": None},
        {"thread_id": " ", "request_kind": "", "source": "  "},
    ]
    for metadata in empty:
        retry = normalize_request("responses", {**body, "client_metadata": metadata})
        assert retry.origin is None, metadata
        assert same_request(original, retry)

    messages: JsonObject = {"model": "served", "messages": [{"role": "user", "content": "Inspect repo."}]}
    headers = {"X-Claude-Code-Session-Id": " ", "x-claude-code-agent-id": ""}
    assert normalize_request("anthropic", messages, headers=headers).origin is None
    headers["X-Claude-Code-Session-Id"] = " s "
    assert normalize_request("anthropic", messages, headers=headers).origin == {
        "kind": "claude-code",
        "session_id": "s",
    }


def test_empty_turn_fields_do_not_hide_codex_delegation() -> None:
    body: JsonObject = {"model": "served", "input": "Inspect repo."}
    metadata: JsonObject = {
        "thread_id": "child",
        "x-codex-parent-thread-id": "root",
        "x-openai-subagent": "collab_spawn",
        "session_source": "subagent:thread_spawn",
    }
    original = normalize_request("responses", {**body, "client_metadata": metadata})
    metadata["x-codex-turn-metadata"] = {
        "thread_id": " ",
        "parent_thread_id": "",
        "subagent_kind": " ",
        "thread_source": "\t",
    }
    retry = normalize_request("responses", {**body, "client_metadata": metadata})
    assert same_request(original, retry)
    assert retry.origin == {
        "kind": "codex",
        "thread_id": "child",
        "parent_thread_id": "root",
        "subagent": "collab_spawn",
        "source": "subagent:thread_spawn",
    }
    metadata["x-codex-turn-metadata"] = {"thread_id": "other"}
    with pytest.raises(ValueError, match="thread_id: conflicting values"):
        normalize_request("responses", {**body, "client_metadata": metadata})


def test_identical_prompts_and_retries_stay_isolated_across_origins(tmp_path: Path) -> None:
    root_origin = {"kind": "claude-code", "session_id": "s1"}
    sub_a = {"kind": "claude-code", "session_id": "s1", "agent_id": "sub-a"}
    sub_b = {"kind": "claude-code", "session_id": "s1", "agent_id": "sub-b"}

    async def run() -> None:
        session = Session(
            {
                "task_id": "origin-isolation",
                "agent": "claude-code",
                "purpose": "training",
                "weight_version": 3,
                "resource_identity": {"logprobs_mode": "processed_logprobs"},
            },
            QwenBytes(END),
            "served",
        )
        first = await session.tito.prepare(None, TASK)
        _generate(session, first, FIRST_OUTPUT, FIRST_REPLY, origin=root_origin)

        # Same prompt from the same caller replays; identical prompt from a delegated subagent must not.
        assert session.replay_source(_request(TASK, origin=root_origin)) == (first.request_id, 0)
        assert session.replay_source(_request(TASK, origin=sub_a)) is None
        assert session.replay_source(_request(HELD, origin=root_origin)) == (first.request_id, 1)
        assert session.replay_source(_request(HELD, origin=sub_a)) is None

        # A failed request from subagent A is superseded only by subagent A's retry, never by subagent B or root.
        failed_a = await session.tito.prepare(None, TASK)
        _generate(session, failed_a, PARTIAL, {"role": "assistant", "content": ""}, "ReadError: cut", origin=sub_a)
        sub_b_call = await session.tito.prepare(None, TASK)
        _generate(session, sub_b_call, RETRY_OUTPUT, RETRY_REPLY, origin=sub_b)
        assert session.requests[failed_a.request_id]["status"] == "failed"

        retry_a = await session.tito.prepare(None, TASK)
        _generate(session, retry_a, RETRY_OUTPUT, RETRY_REPLY, origin=sub_a)
        assert session.requests[failed_a.request_id]["status"] == "superseded"
        assert session.requests[failed_a.request_id]["superseded_by"] == retry_a.request_id

        await session.seal()
        full_dir = await store_trajectory(session, ALL_PARTS, tmp_path / "full")
        slim_dir = await store_trajectory(session, ("rl",), tmp_path / "slim")
        validate_trace(full_dir, completed=False)
        for record in session._generations():
            assert record["origin"] in (root_origin, sub_a, sub_b)
        import json

        full_trace = json.loads((full_dir / "trace.json").read_text())
        slim_trace = json.loads((slim_dir / "trace.json").read_text())
        assert [(r["request_id"], r.get("origin")) for r in full_trace["requests"]] == [
            (r["request_id"], r.get("origin")) for r in slim_trace["requests"]
        ]

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _render):
        asyncio.run(run())


def test_direct_tq_keeps_sampled_failure_inputs_without_wire_chunks() -> None:
    async def run() -> None:
        session = handover_session(
            {"task_id": "trial", "purpose": "training", "tq_collection": "group", "agent": DIRECT_AGENT}
        )
        prepared = session.tito.prepare_single_turn(cast(JsonObject, TASK), [5, 6, 7])
        _generate(session, prepared, PARTIAL, {"role": "assistant", "content": ""}, "ReadError: stopped")
        assert not session.chunks
        outcomes = session.summary()["request_outcomes"]
        assert isinstance(outcomes, list) and isinstance(outcomes[0], dict)
        size = outcomes[0]["wire_bytes"]
        assert isinstance(size, int) and size > 0
        await session.seal()
        with patch.object(tq_export, "publish", return_value="sp://test") as pub:
            await session.publish_tq(("rl",))
            assert pub.call_args.args[2][prepared.request_id]["token_ids"] == list(prepared.token_ids)
        await session.release()

    asyncio.run(run())


def test_inline_sample_returns_only_checked_prompt_ids() -> None:
    for echo in ([5, 6, 7], [], [5, 6, 8]):
        session = handover_session(
            {
                "task_id": "draw",
                "agent": SINGLE_TURN_AGENT,
                "purpose": "training",
                "sample_index": 0,
                "resource_identity": "test",
                "weight_version": 1,
                "prepared_prompt_id": "prepared",
            }
        )
        prepared = session.tito.prepare_single_turn(cast(JsonObject, TASK), [5, 6, 7])
        rid = prepared.request_id
        session.begin(prepared, prepared.chat, _request(prepared.chat))
        session.requests[rid]["effective_sampling"] = {}
        chunk = _chunk(prepared, FIRST_OUTPUT, True)
        if echo:
            chunk["prompt_token_ids"] = echo
        else:
            del chunk["prompt_token_ids"]
        session.chunk(rid, chunk)

        def finish() -> None:
            session.finish(
                prepared,
                list(FIRST_OUTPUT),
                [-0.5] * len(FIRST_OUTPUT),
                dict(FIRST_REPLY),
                "id",
                "stop",
                weight_version_spans=admitted_spans(session, len(FIRST_OUTPUT)),
            )

        if echo and echo != list(prepared.token_ids):
            with pytest.raises(EvidenceError, match="prefix differs"):
                finish()
        else:
            finish()
            assert session.single_turn_sample(rid, {})["prompt_token_ids"] == echo
        asyncio.run(session.release())

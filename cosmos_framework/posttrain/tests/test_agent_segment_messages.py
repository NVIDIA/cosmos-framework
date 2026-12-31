# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Each exported segment carries its last request's normalized messages plus reply, and its tools.

Evidence is built through the production Session API (reserve/begin/chunk/finish and TITO prepare);
only the official renderer is replaced by a byte-level template.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
from typing import cast
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest
from PIL import Image

from cosmos_framework.posttrain.roles.rollout.serving import tq_export
from cosmos_framework.posttrain.roles.rollout.serving.media import MediaOccurrence, RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.tito import ContinuationFamily, PreparedPrompt
from cosmos_framework.posttrain.tests.helpers.agent_session import admitted_spans
from cosmos_framework.posttrain.tests.helpers.agent_trace import (
    ALL_PARTS,
    check_tool_media,
    store_trajectory,
    validate_trace,
)
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

RENDER = "cosmos_framework.posttrain.roles.rollout.serving.tito.render"
END = tuple(b"<|im_end|>\n")
SYSTEM = {"role": "system", "content": "You are a terminal agent."}
TASK = {"role": "user", "content": "List the files, then read them."}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec_command",
            "description": "Run a shell command.",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Show an image file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
]


def _call(call_id: str, name: str, **arguments: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _result(call_id: str, content: str | list) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _body(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part["text"] if part["type"] == "text" else f"<{part['type'].removesuffix('_url')}>" for part in content
        )
    body = content or ""
    if message["role"] == "assistant":
        calls = "".join(
            f"<tool_call>{call['function']['name']}{call['function']['arguments']}</tool_call>"
            for call in message.get("tool_calls", [])
        )
        body = f"<think>{message.get('reasoning') or ''}</think>{body}{calls}"
    return body


def _renderer(media: dict[str, dict]):
    """Byte-level template that keeps every turn's reasoning and records each media occurrence."""

    async def render(client: object, chat: dict) -> RenderedPrompt:
        text = f"<tools>{json.dumps(chat['tools'])}</tools>" if chat.get("tools") else ""
        occurrences = []
        for message_index, message in enumerate(chat["messages"]):
            text += f"<|im_start|>{message['role']}\n{_body(message)}<|im_end|>\n"
            for part_index, part in enumerate(message["content"] if isinstance(message["content"], list) else ()):
                kind = part["type"]
                if kind in ("image_url", "video_url"):
                    artifact = media[part[kind]["url"]]
                    digest = artifact["original"]["sha256"]
                    occurrences.append(
                        MediaOccurrence(message_index, part_index, kind.removesuffix("_url"), digest, digest, artifact)
                    )
        if chat.get("add_generation_prompt", True):
            text += "<|im_start|>assistant\n"
        return RenderedPrompt(tuple(text.encode()), None, {}, tuple(occurrences))

    return render


def _chunk(prepared: PreparedPrompt, output: tuple[int, ...], finished: bool) -> dict:
    return {
        "request_id": "generate-tokens-" + prepared.request_id,
        "worker_id": "engine-0",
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


async def _turn(session: Session, chat: dict, reply: dict, error: str | None = None) -> PreparedPrompt:
    """The proxy's prepare/reserve/begin/chunk/finish sequence for one generation."""
    prepared = await session.tito.prepare(None, chat)
    output = tuple(b"<think>partial") if error else tuple((_body(reply) + "<|im_end|>").encode())
    task = uuid4().hex
    session.reserve(task)
    try:
        session.begin(prepared, prepared.chat, NormalizedRequest("chat", prepared.chat, False, ()))
        session.chunk(prepared.request_id, _chunk(prepared, output, finished=error is None))
        session.finish(
            prepared,
            list(output),
            [-0.5] * len(output),
            reply,
            uuid4().hex,
            None if error else "stop",
            error,
            weight_version_spans=admitted_spans(session, len(output)),
        )
    finally:
        session.release_request(task)
    return prepared


async def _stored(session: Session, directory: Path, *, completed: bool = True) -> tuple[dict, dict]:
    stored = await store_trajectory(session, ALL_PARTS, directory)
    return validate_trace(stored, completed=completed)


def _files(directory: Path) -> list[str]:
    return sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())


def test_append_segment_carries_history_unused_tools_and_its_reply_once(tmp_path: Path) -> None:
    first = {
        "role": "assistant",
        "content": "",
        "reasoning": "list first",
        "tool_calls": [_call("call-1", "exec_command", cmd="ls")],
    }
    parallel = {
        "role": "assistant",
        "content": "Reading both.",
        "reasoning": "read",
        "tool_calls": [
            _call("call-2a", "exec_command", cmd="cat a.txt"),
            _call("call-2b", "exec_command", cmd="cat b.txt"),
        ],
    }
    final = {"role": "assistant", "content": "a.txt says A; b.txt says B.", "reasoning": "summarize"}
    listed = [SYSTEM, TASK, first, _result("call-1", "a.txt\nb.txt")]
    # Parallel results come back in the client's order, not the call order.
    read = [*listed, parallel, _result("call-2b", "B"), _result("call-2a", "A")]

    async def run() -> None:
        session = Session({"task_id": "append"}, QwenBytes(END), "served")
        prepared = [
            await _turn(session, {"messages": messages, "tools": TOOLS}, reply)
            for messages, reply in (([SYSTEM, TASK], first), (listed, parallel), (read, final))
        ]
        assert [p.reason for p in prepared] == ["initial", "append", "append"]
        await session.seal()
        evidence = copy.deepcopy((session.inputs, session.requests, session.segments))
        trace, segments = await _stored(session, tmp_path / "full")
        (segment,) = segments.values()
        assert segment["requests"] == [p.request_id for p in prepared]
        assert segment["messages"] == [*read, final]
        assert [message for message in segment["messages"] if message == final] == [final]
        assert [m["tool_call_id"] for m in segment["messages"] if m["role"] == "tool"] == [
            "call-1",
            "call-2b",
            "call-2a",
        ]
        # The offered tools, including view_image, which no call used.
        assert segment["tools"] == TOOLS and trace["complete"]
        # A segments-only export carries the same bytes; neither export changes the session evidence.
        slim = await store_trajectory(session, ("segments",), tmp_path / "slim")
        name = "segments/000000.json"
        assert _files(slim) == [name, "trace.json"]
        assert (slim / name).read_bytes() == (tmp_path / "full" / name).read_bytes()
        assert (session.inputs, session.requests, session.segments) == evidence

    with patch(RENDER, _renderer({})):
        asyncio.run(run())


def test_each_segment_keeps_its_own_history_and_tools(tmp_path: Path) -> None:
    first = {
        "role": "assistant",
        "content": "",
        "reasoning": "look",
        "tool_calls": [_call("call-1", "exec_command", cmd="ls")],
    }
    done = {"role": "assistant", "content": "Only a.txt.", "reasoning": "one file"}
    branched = {"role": "assistant", "content": "Only b.txt.", "reasoning": "other file"}
    switched = {"role": "assistant", "content": "No shell any more.", "reasoning": "tools changed"}
    restarted = {"role": "assistant", "content": "Fresh start.", "reasoning": "new task"}
    head = [SYSTEM, TASK, first]
    turns = [
        ({"messages": [SYSTEM, TASK], "tools": TOOLS}, first, "initial"),
        ({"messages": [*head, _result("call-1", "a.txt")], "tools": TOOLS}, done, "append"),
        # Resuming from the first reply after its segment moved on.
        ({"messages": [*head, _result("call-1", "b.txt")], "tools": TOOLS}, branched, "branch"),
        (
            {
                "messages": [*head, _result("call-1", "a.txt"), done, {"role": "user", "content": "Now view it."}],
                "tools": TOOLS[1:],
            },
            switched,
            "conditioning_changed",
        ),
        ({"messages": [SYSTEM, {"role": "user", "content": "A different task."}]}, restarted, "history_changed"),
    ]

    async def run() -> None:
        session = Session({"task_id": "splits"}, QwenBytes(END), "served")
        prepared = [await _turn(session, chat, reply) for chat, reply, _ in turns]
        assert [p.reason for p in prepared] == [reason for _, _, reason in turns]
        await session.seal()
        trace, segments = await _stored(session, tmp_path / "trajectory")
        # Files are numbered in creation order: initial (with its append), branch, conditioning, history.
        created = list(dict.fromkeys(p.segment_id for p in prepared))
        assert trace["segments"] == created
        stored = tmp_path / "trajectory" / "segments"
        assert [json.loads((stored / f"{i:06d}.json").read_text())["segment_id"] for i in range(4)] == created
        # The last request of each segment defines its view; an earlier segment never sees later replies.
        expected = {p.segment_id: (chat, reply) for p, (chat, reply, _) in zip(prepared, turns, strict=True)}
        assert set(segments) == set(expected) and len(segments) == 4
        for segment_id, (chat, reply) in expected.items():
            assert segments[segment_id]["messages"] == [*chat["messages"], reply]
            assert segments[segment_id]["tools"] == chat.get("tools", [])

    with patch(RENDER, _renderer({})):
        asyncio.run(run())


def test_failed_generations_never_reach_segment_messages(tmp_path: Path) -> None:
    first = {
        "role": "assistant",
        "content": "",
        "reasoning": "look",
        "tool_calls": [_call("call-1", "exec_command", cmd="ls")],
    }
    partial = {"role": "assistant", "content": "Half an ans"}
    opening = {"messages": [SYSTEM, TASK], "tools": TOOLS}
    follow = {"messages": [SYSTEM, TASK, first, _result("call-1", "a.txt")], "tools": TOOLS}

    async def run() -> None:
        # Aborted after one completed generation: the open segment ends at that reply.
        aborted = Session({"task_id": "aborted"}, QwenBytes(END), "served")
        kept = await _turn(aborted, opening, first)
        await _turn(aborted, follow, partial, error="CancelledError: agent deadline")
        await aborted.abort()
        _, segments = await _stored(aborted, tmp_path / "aborted", completed=False)
        assert segments[kept.segment_id]["status"] == "open"
        assert segments[kept.segment_id]["messages"] == [SYSTEM, TASK, first]

    with patch(RENDER, _renderer({})):
        asyncio.run(run())


def test_unsubmitted_tool_results_stay_in_native_events(tmp_path: Path) -> None:
    last = {
        "role": "assistant",
        "content": "Saving the report.",
        "reasoning": "finish",
        "tool_calls": [_call("call-9", "exec_command", cmd="cp report.json /app/output/")],
    }
    chat = {"messages": [SYSTEM, TASK], "tools": TOOLS}
    observation = {
        "step_id": 2,
        "source": "agent",
        "message": "",
        "observation": {"results": [{"source_call_id": "call-9", "content": "copied"}]},
    }

    async def run() -> None:
        observed = Session({"task_id": "observed"}, QwenBytes(END), "served")
        await _turn(observed, chat, last)
        await observed.update_events([observation])
        await observed.seal()
        trace, segments = await _stored(observed, tmp_path / "observed")
        # The native result was never a model input, so the view ends at the call.
        assert next(iter(segments.values()))["messages"] == [SYSTEM, TASK, last]
        atif = json.loads((tmp_path / "observed" / "atif.json").read_text())
        results = [r for step in atif["steps"] for r in step.get("observation", {}).get("results", [])]
        assert [(r["source_call_id"], r["content"]) for r in results] == [("call-9", "copied")] and trace["complete"]

        unresolved = Session({"task_id": "unresolved"}, QwenBytes(END), "served")
        await _turn(unresolved, chat, last)
        await unresolved.seal()
        trace, segments = await _stored(unresolved, tmp_path / "unresolved")
        assert next(iter(segments.values()))["messages"] == [SYSTEM, TASK, last] and not trace["complete"]
        atif = json.loads((tmp_path / "unresolved" / "atif.json").read_text())
        assert atif["extra"]["unresolved_tool_calls"] == ["call-9"]

    with patch(RENDER, _renderer({})):
        asyncio.run(run())


@pytest.fixture
def media(tmp_path: Path) -> tuple[dict[str, dict], str, str]:
    """Processor artifacts for a data-URL image and an http video, keyed by the client's URL."""

    def artifact(source: Path, decoded: np.ndarray, modality: str) -> dict:
        buffer = io.BytesIO()
        np.save(buffer, decoded, allow_pickle=False)
        source.with_suffix(".npy").write_bytes(buffer.getvalue())

        def identity(path: Path) -> dict:
            data = path.read_bytes()
            return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}

        return {"modality": modality, "original": identity(source), "decoded": identity(source.with_suffix(".npy"))}

    image = Image.new("RGB", (8, 8), "navy")
    png = tmp_path / "rendered.png"
    image.save(png)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(64)))
    image_url = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
    video_url = "https://example.invalid/clip.mp4"
    registry = {
        image_url: artifact(png, np.asarray(image), "image"),
        video_url: artifact(clip, np.zeros((2, 2, 2, 3), np.uint8), "video"),
    }
    return registry, image_url, video_url


def test_media_blocks_keep_client_urls_at_their_positions(tmp_path: Path, media: tuple) -> None:
    registry, image_url, video_url = media
    image = {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}}
    video = {"type": "video_url", "video_url": {"url": video_url}}
    task = {"role": "user", "content": [{"type": "text", "text": "Compare the image with the clip."}, image, video]}
    look = {
        "role": "assistant",
        "content": "",
        "reasoning": "look again",
        "tool_calls": [_call("call-5", "view_image", path="/app/rendered.png")],
    }
    answer = {"role": "assistant", "content": "Both are navy.", "reasoning": "same color"}
    # The same image returns through a tool: one stored artifact, two occurrences.
    follow = [SYSTEM, task, look, _result("call-5", [image])]

    async def run() -> None:
        session = Session({"task_id": "media"}, QwenBytes(END), "served")
        await _turn(session, {"messages": [SYSTEM, task], "tools": TOOLS}, look)
        final = await _turn(session, {"messages": follow, "tools": TOOLS}, answer)
        await session.seal()
        trace, segments = await _stored(session, tmp_path / "full")
        # The ATIF keeps the tool-returned image as a structured block of the actual file.
        check_tool_media(tmp_path / "full", trace, registry[image_url]["original"]["sha256"])
        segment = segments[final.segment_id]
        assert segment["messages"] == [*follow, answer]
        record = next(r for r in trace["requests"] if r["request_id"] == final.request_id)
        positions = [(m["message_index"], m["part_index"], m["modality"]) for m in record["media"]]
        assert positions == [(1, 1, "image"), (1, 2, "video"), (3, 0, "image")]
        for message_index, part_index, modality in positions:
            # The client's block, URL and detail included, at the occurrence the renderer recorded.
            assert (
                segment["messages"][message_index]["content"][part_index] == {"image": image, "video": video}[modality]
            )
        # A segments-only export still carries the processor artifacts the trace references.
        slim = await store_trajectory(session, ("segments",), tmp_path / "slim")
        name = "segments/000000.json"
        media_files = ["media/clip.mp4", "media/clip.npy", "media/rendered.npy", "media/rendered.png"]
        assert _files(slim) == sorted([*media_files, name, "trace.json"])
        assert json.loads((slim / name).read_text()) == segment

    with patch(RENDER, _renderer(registry)):
        asyncio.run(run())


def test_exported_messages_use_chat_key_order_with_unchanged_values(tmp_path: Path, media: tuple) -> None:
    registry, image_url, _ = media
    # The key order of vLLM's validated dump: whichever OpenAI or vLLM TypedDict matched.
    task = {
        "content": [
            {"text": "Describe the image.", "type": "text"},
            {"image_url": {"url": image_url}, "type": "image_url"},
        ],
        "role": "user",
    }
    look = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call-7", "function": {"arguments": "{}", "name": "view_image"}, "type": "function"}],
        "reasoning": "look",
    }
    seen = {"content": "navy square", "role": "tool", "tool_call_id": "call-7"}
    answer = {"role": "assistant", "content": "A navy square.", "reasoning": "done"}

    async def run() -> None:
        session = Session({"task_id": "key-order"}, QwenBytes(END), "served")
        await _turn(session, {"messages": [SYSTEM, task], "tools": TOOLS}, look)
        final = await _turn(session, {"messages": [SYSTEM, task, look, seen], "tools": TOOLS}, answer)
        await session.seal()
        evidence = copy.deepcopy(session.inputs)
        stored = await store_trajectory(session, ("segments",), tmp_path / "trajectory")
        exported = json.loads((stored / "segments" / "000000.json").read_text())["messages"]
        assert exported == [SYSTEM, task, look, seen, answer]
        assert [list(message) for message in exported] == [
            ["role", "content"],
            ["role", "content"],
            ["role", "content", "reasoning", "tool_calls"],
            ["role", "tool_call_id", "content"],
            ["role", "content", "reasoning"],
        ]
        assert [list(part) for part in exported[1]["content"]] == [["type", "text"], ["type", "image_url"]]
        (call,) = exported[2]["tool_calls"]
        assert (list(call), list(call["function"])) == (["id", "type", "function"], ["name", "arguments"])
        # Only the export is reordered; the recorded input keeps what the renderer received.
        recorded = session.inputs[final.request_id]["chat"]["messages"]
        assert session.inputs == evidence and list(recorded[3]) == ["content", "role", "tool_call_id"]

    with patch(RENDER, _renderer(registry)):
        asyncio.run(run())


def test_compact_history_preserves_each_branch_and_full_request_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POSTTRAIN_ASYNC_PUBLICATION", "1")
    first = {
        "role": "assistant",
        "content": "",
        "reasoning": "consider",
        "tool_calls": [_call("call-1", "exec_command", cmd="ls")],
    }
    second = {"role": "assistant", "content": "done"}
    prefix = [SYSTEM, TASK, first]
    a = [*prefix, _result("call-1", "A")]
    b = [*prefix, _result("call-1", "B")]
    c = [*a, second, {"role": "user", "content": "continue"}]

    async def run(mode: str) -> None:
        metadata = {"task_id": "test", "agent": "dsh", "purpose": "training", "weight_version": 0}
        if mode == "evaluation":
            metadata["purpose"] = mode
        if mode == "tq":
            metadata.update(tq_collection="test", tq_sft=True)
        # The fixture provides the read-only continuation settings as class attributes.
        session = Session(metadata, cast(ContinuationFamily, QwenBytes(END)), "served")
        turns = []
        for messages, reply in [([SYSTEM, TASK], first), (a, second), (c, second), (b, second)]:
            turns.append(await _turn(session, copy.deepcopy({"messages": messages, "tools": TOOLS}), reply))
        assert [t.reason for t in turns] == ["initial", "append", "append", "branch"]
        for index, (prompt, snap) in enumerate(zip(turns, session.tito.snapshots, strict=True)):
            rid = prompt.request_id
            output = session.requests[rid]["output_token_ids"]
            assert isinstance(output, list) and snap.tokens() == prompt.token_ids + tuple(output)
            assert "prompt_token_ids" not in session.requests[rid]
            assert (session.inputs[rid]["token_ids"] is not None) == (index >= 2)
        assert session.tito.snapshots[0].history[0] is session.tito.snapshots[1].history[0]
        await session.seal()
        if mode == "tq":
            assert not session.chunks
            with (
                patch.object(tq_export, "publish", return_value="sp://test") as rl,
                patch.object(tq_export, "publish_sft_snapshot", return_value={"ok": True}) as sft,
            ):
                await session.publish_sft()
                await session.publish_tq(("rl",))
                inputs = rl.call_args.args[2]
                assert set(inputs) == {t.request_id for t in turns[2:]}
                for t in turns[2:]:
                    assert inputs[t.request_id]["token_ids"] == list(t.token_ids)
                left, right = sft.call_args.args[2]
                assert left["messages"][-2:] == [c[-1], second]
                assert right["messages"][-2:] == [b[-1], second]
                assert left["tools"] == right["tools"] == TOOLS
        else:
            directory = tmp_path / mode
            await _stored(session, directory)
            for t in turns:
                saved = json.loads((directory / "requests" / t.request_id / "input.json").read_bytes())
                assert saved["token_ids"] == list(t.token_ids)
                assert saved["client_request"] == saved["chat"] == t.chat
            # Export must not rematerialize all prompts in the retained session.
            assert session.inputs[turns[0].request_id]["token_ids"] is None
        await session.release()
        assert not session.chunks and not session.inputs and not session.tito.snapshots

    with patch(RENDER, _renderer({})):
        for mode in ("training", "evaluation", "tq"):
            asyncio.run(run(mode))

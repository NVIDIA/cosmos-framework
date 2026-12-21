# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Independent wire-to-request-to-segment checks shared by real Agent E2Es."""

from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

ALL_PARTS = ("segments", "atif", "requests")


def input_file(record: dict) -> Path:
    return Path("requests") / record["request_id"] / "input.json"


def _extract(data: bytes, destination: Path) -> Path:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as archive:
        archive.extractall(destination, filter="data")
    assert (destination / "trace.json").is_file(), "Trajectory archive ended before its final trace.json"
    return destination


async def store_trajectory(session, parts: tuple[str, ...], destination: Path) -> Path:
    """Extract Session.trajectory's archive the way the controller does, without HTTP."""
    return _extract(b"".join([chunk async for chunk in session.trajectory(parts)]), destination)


def fetch_trajectory(admin, session_id: str, destination: Path, parts: tuple[str, ...] = ALL_PARTS) -> Path:
    """Store a sealed or aborted session's trajectory through a synchronous httpx admin client."""
    response = admin.post(f"/admin/sessions/{session_id}/trajectory", json={"parts": list(parts)})
    response.raise_for_status()
    return _extract(response.content, destination)


def check_trace(
    trace: dict,
    segments: dict[str, dict],
    chunks: dict[str, list[dict]],
    inputs: dict[str, dict],
    *,
    single_segment: bool = False,
    completed: bool = True,
) -> None:
    """Check exported semantics independently of the writer and its file hashes."""
    records = {record["request_id"]: record for record in trace["requests"]}
    assert records and len(records) == len(trace["requests"]), "Duplicate or missing generation records"
    assert set(records) == set(chunks) == set(inputs), "Wire/input evidence does not cover every request"
    assert len(trace["segments"]) == len(set(trace["segments"])), "Duplicate segment inventory"
    assert set(trace["segments"]) == set(segments), "Segment files differ from the trace inventory"
    if single_segment:
        assert len(segments) == 1, "Ordinary continuation incorrectly created another segment"
    for request_id, record in records.items():
        if completed:
            assert record["status"] == "completed", f"{request_id}: generation did not complete"
        # A failed generation owns no segment; its received tokens remain only in its record and wire.
        assert record["segment_recorded"] == (record["status"] == "completed"), (
            f"{request_id}: only a completed generation may extend a segment"
        )
        wire_ids, wire_probs = [], []
        prompt = None
        workers, engine_ids, finish_reasons = set(), set(), []
        if not chunks[request_id]:
            # A request that failed before the backend accepted it (e.g. at the agent deadline)
            # has no wire evidence.
            assert not completed and record["status"] != "completed", f"{request_id}: no retained backend wire evidence"
            assert not record["prompt_tokens"] and not record["output_token_ids"], (
                f"{request_id}: exported tokens without backend wire evidence"
            )
            continue
        for chunk in chunks[request_id]:
            workers.add(chunk["worker_id"])
            engine_ids.add(chunk["request_id"])
            if chunk.get("prompt_token_ids") is not None:
                assert prompt is None or prompt == chunk["prompt_token_ids"], "Backend changed its actual prompt"
                prompt = chunk["prompt_token_ids"]
                assert (chunk.get("mm_placeholders") or {}) == record["media_positions"], (
                    "Trace media positions differ from backend wire evidence"
                )
            for choice in chunk.get("choices", []):
                assert choice["index"] == 0, "Unexpected additional generation choice"
                token_ids = choice.get("token_ids") or []
                entries = (choice.get("logprobs") or {}).get("content") or []
                assert len(token_ids) == len(entries), "Backend IDs/logprobs were already misaligned"
                assert all(
                    entry["token"] == f"token_id:{token_id}" for token_id, entry in zip(token_ids, entries, strict=True)
                ), "Backend token/logprob positions differ"
                # Invisible EOS/control chunks still own sampled tokens and probabilities.
                wire_ids.extend(token_ids)
                wire_probs.extend(entry["logprob"] for entry in entries)
                if choice.get("finish_reason") is not None:
                    finish_reasons.append(choice["finish_reason"])
        assert prompt == inputs[request_id]["token_ids"] and record["prompt_tokens"] == len(prompt), (
            "Prepared, backend and exported prompts differ"
        )
        assert workers == {record["worker_id"]} and None not in workers, "Backend worker identity changed"
        assert engine_ids == {record["engine_request_id"]}, "Backend request identity changed"
        assert wire_ids == record["output_token_ids"], "Trace changed backend output tokens, including EOS"
        assert wire_probs == record["output_logprobs"], "Trace probabilities differ from backend wire evidence"
        assert (wire_ids or record["status"] != "completed") and all(
            type(prob) in (int, float) and math.isfinite(prob) for prob in wire_probs
        ), "Generated logprobs must be finite numbers"
        assert record["media_positions"] == (inputs[request_id]["features"] or {}).get("mm_placeholders", {}), (
            "Prepared and exported media positions differ"
        )
        if record["status"] == "completed":
            assert finish_reasons == [record["finish_reason"]], "Backend terminal event was missing or duplicated"
    owned = [request_id for segment in segments.values() for request_id in segment["requests"]]
    assert Counter(owned) == Counter({rid: 1 for rid, record in records.items() if record["status"] == "completed"}), (
        "Every completed request must be owned by exactly one segment, and no failed request by any"
    )
    # TITO's ancestry is the completed generations: a retry after a failed first request is initial too.
    seen = set()
    for record in trace["requests"]:
        reason = record["split_reason"]
        assert reason in {
            "initial",
            "append",
            "branch",
            "history_changed",
            "conditioning_changed",
        }, "Unknown split reason"
        assert (reason == "initial") == (not seen), (
            "Only the first request must be initial, or retries before the first completed one"
        )
        parent_id = record["parent_request_id"]
        if reason == "initial":
            assert parent_id is None, "Initial request cannot have a parent"
        if reason in {"append", "branch", "conditioning_changed"}:
            assert parent_id is not None, "Continuation has no parent request"
        if parent_id is not None:
            assert parent_id in seen, "Parent must be an earlier completed request from this session"
        if record["split_reason"] in {"append", "branch"}:
            parent = records[parent_id]
            prefix = inputs[parent_id]["token_ids"] + parent["output_token_ids"]
            assert inputs[record["request_id"]]["token_ids"][: len(prefix)] == prefix, (
                "Continuation lost the parent's raw prefix"
            )
            assert (record["segment_id"] == parent["segment_id"]) == (record["split_reason"] == "append"), (
                "Append/branch segment ownership disagrees with its parent"
            )
        if record["status"] == "completed":
            seen.add(record["request_id"])
    for segment_id, segment in segments.items():
        assert segment["segment_id"] == segment_id and segment["requests"], "Invalid or empty segment"
        first = records[segment["requests"][0]]
        assert (segment["split_reason"], segment["parent_request_id"]) == (
            first["split_reason"],
            first["parent_request_id"],
        ), "Segment ancestry differs from its first request"
        ids, mask, probs = (segment[key] for key in ("token_ids", "loss_mask", "token_logprobs"))
        assert len(ids) == len(mask) == len(probs), "Token/mask/probability lengths disagree"
        assert all(type(value) is int and value in (0, 1) for value in mask), "Loss mask must contain only 0 or 1"
        assert all(prob is None for prob, keep in zip(probs, mask, strict=True) if not keep), (
            "Context tokens must not own logprobs"
        )
        previous_end = 0
        previous_request = None
        for request_id in segment["requests"]:
            assert request_id in records, "Segment owns an unknown request"
            record = records[request_id]
            assert record["segment_id"] == segment_id, "Request is owned by the wrong segment"
            offset = record["output_offset"]
            output, probabilities = record["output_token_ids"], record["output_logprobs"]
            assert type(offset) is int and offset >= previous_end, "Output offsets overlap or run backwards"
            # The prepared input equals the Engine prompt when wire evidence exists (checked above).
            prompt_ids = inputs[request_id]["token_ids"]
            assert offset == len(prompt_ids) and ids[:offset] == prompt_ids, (
                "Engine prompt differs from the exact segment prefix"
            )
            assert mask[previous_end:offset] == [0] * (offset - previous_end), "Inserted context owns actions"
            end = offset + len(output)
            assert ids[offset:end] == output and mask[offset:end] == [1] * len(output), (
                "Segment omitted or changed sampled tokens, including EOS"
            )
            assert probs[offset:end] == probabilities, "Segment generated logprobs differ from the request"
            if previous_request is not None:
                assert record["parent_request_id"] == previous_request and record["split_reason"] == "append", (
                    "One segment must be a linear chain of appends"
                )
            for spans in record["media_positions"].values():
                for span in spans:
                    start, length = span["offset"], span["length"]
                    assert 0 <= start and length > 0 and start + length <= offset, "Media span escapes the prompt"
                    assert mask[start : start + length] == [0] * length, "Media tokens own actions"
            previous_end, previous_request = end, request_id
        assert previous_end == len(ids), "Segment contains an unowned tail"
        # The structured view is the last owned request's normalized chat plus its reply, exactly once.
        last = segment["requests"][-1]
        chat = inputs[last]["chat"]
        assert segment["messages"] == [*chat["messages"], records[last]["reply"]], (
            "Segment messages differ from its last request's normalized history and reply"
        )
        assert segment["tools"] == chat.get("tools", []), "Segment tools differ from its last request's tools"
        assert all(_chat_key_order(message) for message in segment["messages"]), (
            "Segment messages are not in Chat Completions key order"
        )
    # A segment is created when its first generation completes; the inventory, and so the file
    # numbering, follows that order.
    created = [records[segments[segment_id]["requests"][0]]["completed_at"] for segment_id in trace["segments"]]
    assert created == sorted(created), "Segment inventory is not in creation order"


def _chat_key_order(message: dict) -> bool:
    """Whether the conventional keys lead, in order: role first, a tool result's call ID before its
    content, and tool calls as id/type/function(name, arguments)."""

    def leads(value: dict, keys: tuple[str, ...]) -> bool:
        present = [key for key in keys if key in value]
        return list(value)[: len(present)] == present

    parts = message["content"] if isinstance(message.get("content"), list) else []
    return (
        leads(message, ("role", "name", "tool_call_id", "content", "reasoning", "tool_calls"))
        and all(leads(part, ("type",)) for part in parts)
        and all(
            leads(call, ("id", "type", "function")) and leads(call["function"], ("name", "arguments"))
            for call in message.get("tool_calls") or []
        )
    )


def validate_trace(
    directory: Path, *, single_segment: bool = False, completed: bool = True
) -> tuple[dict, dict[str, dict]]:
    """Check a trajectory stored with every part: complete runs, or E2E cancellations after output.

    Stored media references (``trace_refs``) are restored first: the checks read what the client sent.
    """
    from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import restore, trajectory_reader

    read = trajectory_reader(directory)
    trace = json.loads((directory / "trace.json").read_text())
    names = sorted(path.name for path in (directory / "segments").glob("*.json"))
    assert names == [f"{index:06d}.json" for index in range(len(trace["segments"]))], (
        "Segment files are not numbered by the trace inventory"
    )
    segments = {
        segment_id: restore(json.loads((directory / "segments" / f"{index:06d}.json").read_text()), read)
        for index, segment_id in enumerate(trace["segments"])
    }
    generations = check_retry_markers(trace)
    for record in trace["requests"]:
        if record not in generations:
            assert not (directory / "requests" / record["request_id"]).exists(), "A retry marker exported a request"
    chunks = {
        record["request_id"]: [
            json.loads(line)
            for line in (directory / "requests" / record["request_id"] / "chunks.jsonl").read_text().splitlines()
        ]
        for record in generations
    }
    inputs = {
        record["request_id"]: restore(json.loads((directory / input_file(record)).read_text()), read)
        for record in generations
    }
    check_trace(
        {**trace, "requests": generations}, segments, chunks, inputs, single_segment=single_segment, completed=completed
    )
    return trace, segments


def check_retry_markers(trace: dict) -> list[dict]:
    """Check the retry markers and return the generation records.

    A superseded generation keeps only its mark and failure fields, naming the request that replaced it; a replay
    names a completed generation, whose reply it re-sent.
    """
    from cosmos_framework.posttrain.roles.rollout.serving.sessions import RETRY_MARKERS

    records = {record["request_id"]: record for record in trace["requests"]}
    for record in trace["requests"]:
        if record["status"] == "superseded":
            # The proxy's failure fields stay with the mark, when it recorded them.
            mark = set(record) - {"reason", "upstream_status", "committed"}
            assert mark == {"request_id", "status", "superseded_by", "started_at", "completed_at", "error"}, (
                "A superseded generation kept more than its mark"
            )
            assert records[record["superseded_by"]]["status"] in {"completed", "replayed"}, (
                "A generation was superseded by a request that did not complete"
            )
        elif record["status"] == "replayed":
            assert set(record) == {"request_id", "status", "replay_of", "started_at", "completed_at"}
            assert records[record["replay_of"]]["status"] == "completed", "A replay re-sent no completed reply"
    return [record for record in trace["requests"] if record["status"] not in RETRY_MARKERS]


def check_tool_media(directory: Path, trace: dict, source_digest: str) -> None:
    """Require the actual tool image in a later model request and the matching ATIF observation."""
    atif = json.loads((directory / "atif.json").read_text())
    observations = [
        observation for step in atif["steps"] for observation in step.get("observation", {}).get("results", [])
    ]
    previous_calls = {}
    matched = False
    for record in trace["requests"]:
        captured = json.loads((directory / input_file(record)).read_text())
        for media in record["media"]:
            if media["source_digest"] != source_digest:
                continue
            message = captured["chat"]["messages"][media["message_index"]]
            if message["role"] != "tool":
                continue
            call_id = message["tool_call_id"]
            assert call_id in previous_calls, "Tool media has no preceding model-generated call"
            assert any(
                (item["source_digest"], item["message_index"], item["part_index"])
                == (source_digest, media["message_index"], media["part_index"])
                for item in captured["media"]
            ), "Tool media was absent from the actual prepared input"
            matches = [item for item in observations if item["source_call_id"] == call_id]
            assert len(matches) == 1, "ATIF did not retain exactly one matching tool observation"
            content = matches[0]["content"]
            assert isinstance(content, list), "ATIF stringified a tool media result"
            block = content[media["part_index"]]
            assert block["type"] == "image", "ATIF lost the structured image type"
            for relative in (block["source"]["path"], media["artifacts"]["original"]["path"]):
                path = (directory / relative).resolve()
                assert path.is_relative_to(directory.resolve()), "Tool media escaped the published artifact"
                assert hashlib.sha256(path.read_bytes()).hexdigest() == source_digest, (
                    "ATIF/tool media differs from the actual image"
                )
            matched = True
        previous_calls.update((call["id"], call) for call in record["reply"].get("tool_calls", []))
    assert matched, "Rendered image never returned through a tool to a later model request"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Export selected successful training attempts to text-only SFT JSONL.

Use a local immutable collection and attempt directory names from state/attempts.
Select one successful binary-reward trial per unit and supply the run's registered
primary reward key. This tool does not select retries.
Trust the published v5 manifests. Verify their result records and independent SFT
receipts without opening the primary RL data, which may already have expired.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from cosmos_framework.posttrain.data.datasets.sft import normalize_row
from cosmos_framework.posttrain.data.packer.agent_episode import (
    EVENT_ATTRIBUTED_AGENTS,
    read_sft_episode,
    root_sft_segments,
)
from cosmos_framework.posttrain.data.packer.sft import contains_reserved_delimiters
from cosmos_framework.posttrain.roles.rollout.serving.identity import tokenizer_files_digest
from cosmos_framework.posttrain.roles.rollout.serving.sessions import RETRY_MARKERS
from cosmos_framework.posttrain.roles.rollout.serving.sft_export import SFT_TRACE_PROTOCOL


def _directory(parent: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Invalid directory name")
    path = parent / name
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Expected a directory without symbolic links: {path}")
    return path


def _read(path: Path, files: dict | None = None, key: str = "") -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file without symbolic links: {path}")
    raw = path.read_bytes()
    if files is not None and files.get(key or path.name) != {
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }:
        raise ValueError(f"Inventory digest or size mismatch: {path}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def _result(directory: Path, primary_reward: str) -> dict:
    manifest = _read(directory / "manifest.json")
    if (
        manifest.get("protocol") != "posttrain.agent-attempt.v5"
        or manifest.get("complete") is not True
        or not isinstance(manifest.get("files"), dict)
    ):
        raise ValueError("Invalid attempt manifest")
    result = _read(directory / "result.json", manifest["files"])
    if (
        type(result.get("attempt")) is not int
        or result["attempt"] < 1
        or type(manifest.get("attempt")) is not int
        or result["attempt"] != manifest["attempt"]
    ):
        raise ValueError("Invalid attempt number")
    for key in ("unit_id", "identity_sha256", "service_identity_sha256"):
        if not isinstance(result.get(key), str) or not result[key] or result[key] != manifest.get(key):
            raise ValueError(f"Attempt identity mismatch: {key}")
    rewards = result.get("rewards")
    receipt = result.get("sft_trajectory")
    if (
        result.get("status") != "completed"
        or result.get("purpose", "training") != "training"
        or result.get("success") is not True
        or type(result.get("primary_score")) not in (int, float)
        or result["primary_score"] != 1
        # Match Posttrain training_score even when the producer also published a fallback 1.
        or not isinstance(rewards, dict)
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in rewards.values())
        # A successful auxiliary metric must never stand in for the configured primary reward.
        or rewards.get(primary_reward) != result["primary_score"]
        or rewards.get("infra_error")
        or rewards.get("grader_error")
        or result.get("artifact_complete") is not True
        or any(
            result.get(k) is not None
            for k in ("execution_exception", "score_error", "harness_failure", "finalize_error")
        )
        or not isinstance(receipt, dict)
        or receipt.get("status") != "saved"
        or receipt.get("parts") != ["sft"]
        or receipt.get("protocol") != SFT_TRACE_PROTOCOL
        or receipt.get("state") != "SEALED"
        or receipt.get("complete") is not True
        or not isinstance(result.get("session_id"), str)
        or receipt.get("session_id") != result["session_id"]
        or type(receipt.get("attempts")) is not int
        or receipt["attempts"] < 1
        or receipt.get("abort_reason") is not None
        or receipt.get("error") is not None
        or not isinstance(receipt.get("files"), dict)
        or "tq_uri" in receipt
    ):
        raise ValueError("Expected a successful attempt with a complete sealed SFT receipt")
    return result


def _check_turns(messages: list[dict], generated: int, previous_calls: list[dict]) -> int:
    """Check each row independently, then verify the adjacent split's last echoed assistant turn."""
    assistants = [message for message in messages if message["role"] == "assistant"]
    history = len(assistants) - generated
    if previous_calls:
        # JSON distinguishes boolean and integer arguments even when Python equality does not.
        replay = assistants[history - 1].get("tool_calls") if history else None
        if json.dumps(replay, sort_keys=True, allow_nan=False) != json.dumps(
            previous_calls, sort_keys=True, allow_nan=False
        ):
            raise ValueError("Missing or changed tool call replay across segments")

    pending = set()
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "system" and index:
            raise ValueError("System message must be first")
        if role == "tool":
            if message["tool_call_id"] not in pending:
                raise ValueError("Unexpected tool response")
            pending.remove(message["tool_call_id"])
        elif pending:
            raise ValueError("Expected all tool responses before the next turn")
        calls = message.get("tool_calls") or []
        if calls and role != "assistant":
            raise ValueError("Tool calls require an assistant turn")
        for call in calls:
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Invalid tool call ID")
            if call_id in pending:
                raise ValueError("Duplicate tool call ID in one message")
            pending.add(call_id)
    # read_sft_episode guarantees an assistant at the end. Only that turn may still owe results.
    return history


def _rows(root: Path, result: dict, tokenizer_sha: str) -> list[dict]:
    receipt = result["sft_trajectory"]
    folder = _directory(_directory(root, "sft_trajectories"), result.get("session_id"))
    if receipt.get("directory") != folder.relative_to(root).as_posix():
        raise ValueError("SFT receipt directory mismatch")
    files = receipt["files"]
    trace = _read(folder / "trace.json", files)
    if (
        any(trace.get(key) != receipt[key] for key in ("protocol", "session_id", "state"))
        or trace.get("complete") is not True
        or trace.get("abort_reason") is not None
    ):
        raise ValueError("SFT trace identity or completion mismatch")
    metadata = trace.get("metadata", {})
    if (
        not isinstance(metadata, dict)
        or metadata.get("purpose") != "training"
        or not isinstance(metadata.get("resource_identity"), dict)
        or metadata.get("resource_identity", {}).get("tokenizer_sha256") != tokenizer_sha
    ):
        raise ValueError("Expected a training trace with the selected tokenizer")
    # Event attribution can consult a separate trial directory. Require self-contained evidence.
    agent = metadata.get("agent")
    if not isinstance(agent, str) or not agent or agent.strip() != agent:
        raise ValueError("Missing or invalid training agent")
    if agent in EVENT_ATTRIBUTED_AGENTS and "subagent_response_ids" not in trace:
        raise ValueError("Missing local attribution evidence")
    ids = trace.get("segments")
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(k, str) and k for k in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid SFT segment IDs")
    paths = _directory(folder, "segments")
    names = [f"{i:06d}.json" for i in range(len(ids))]
    if (
        set(files) != {"trace.json", *(f"segments/{n}" for n in names)}
        or {p.name for p in folder.iterdir()} != {"trace.json", "segments"}
        or {p.name for p in paths.iterdir()} != set(names)
    ):
        raise ValueError("Unexpected SFT inventory")
    if not isinstance(trace.get("requests"), list):
        raise ValueError("Missing SFT requests")
    requests: dict[str, list[str]] = {k: [] for k in ids}
    seen = set()
    for record in trace["requests"]:
        rid = record.get("request_id") if isinstance(record, dict) else None
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError("Invalid or duplicate SFT request")
        seen.add(rid)
        if record.get("status") in RETRY_MARKERS:
            continue
        key = record.get("segment_id")
        times = record.get("started_at"), record.get("completed_at")
        if (
            record.get("status") != "completed"
            or not isinstance(key, str)
            or key not in requests
            or type(record.get("output_tokens")) is not int
            or record["output_tokens"] < 0
            or not all(type(t) in (int, float) and math.isfinite(t) for t in times)
            or times[0] > times[1]
        ):
            raise ValueError("Invalid or incomplete SFT request")
        requests[key].append(rid)
    for name, key in zip(names, ids, strict=True):
        data = _read(paths / name, files, f"segments/{name}")
        if data.get("status") != "completed" or data.get("requests") != requests[key]:
            raise ValueError("Invalid segment status or request order")
        # Reject media before either the episode reader or the JSONL loader can resolve a reference.
        if not isinstance(data.get("messages"), list) or not all(isinstance(m, dict) for m in data["messages"]):
            raise ValueError("Invalid SFT messages")
        for message in data["messages"]:
            content = message.get("content")
            if isinstance(content, list) and any(not isinstance(p, dict) or p.get("type") != "text" for p in content):
                raise ValueError("Only text messages are supported")

    episode = read_sft_episode(folder)
    segments = root_sft_segments(episode)
    if episode.truncated or len(segments) != len(episode.segments):
        raise ValueError("Expected an untruncated single-agent episode")
    rows = []
    previous_calls = []
    for segment in segments:
        history = _check_turns(segment.messages, len(segment.requests), previous_calls)
        row = {"messages": segment.messages, "tools": segment.tools}
        if contains_reserved_delimiters(row):
            raise ValueError("Reserved chat delimiter")
        previous_calls = segment.messages[-1].get("tool_calls") or []
        if previous_calls:
            if segment is segments[-1]:
                raise ValueError("Unresolved final tool call")
            row["meta"] = {"split_segment": True}
        if history:
            row["supervise_last_k"] = len(segment.requests)
        rows.append(normalize_row(row, None, label=segment.segment_id))
    return rows


def export_sft(collection: Path, attempts: Sequence[str], tokenizer: Path, output: Path, *, primary_reward: str) -> int:
    """Publish a fresh JSONL only if every explicitly selected attempt qualifies."""
    if not isinstance(primary_reward, str) or not primary_reward.strip():
        raise ValueError("Supply the registered primary reward key")
    if not attempts or collection.is_symlink() or not (tokenizer / "tokenizer.json").is_file():
        raise ValueError("Supply attempts, a local collection and a local tokenizer")
    destination = output.parent.resolve(strict=True)
    if destination.is_relative_to(collection.resolve()) or destination.is_relative_to(tokenizer.resolve()):
        raise ValueError("Output must be outside the collection and tokenizer directories")
    parent = _directory(_directory(collection, "state"), "attempts")
    digest = tokenizer_files_digest(str(tokenizer))
    sessions, units = set(), set()
    count = 0
    with tempfile.NamedTemporaryFile(dir=destination, mode="w", encoding="utf-8") as stream:
        for name in attempts:
            result = _result(_directory(parent, name), primary_reward)
            if result["unit_id"] in units or result["session_id"] in sessions:
                raise ValueError("Duplicate unit or session")
            units.add(result["unit_id"])
            sessions.add(result["session_id"])
            for row in _rows(collection, result, digest):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                count += 1
        stream.flush()
        os.link(stream.name, destination / output.name)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-reward", required=True, help="Primary reward key registered for the training run")
    parser.add_argument("attempts", nargs="+")
    args = parser.parse_args()
    print(export_sft(args.collection, args.attempts, args.tokenizer, args.output, primary_reward=args.primary_reward))

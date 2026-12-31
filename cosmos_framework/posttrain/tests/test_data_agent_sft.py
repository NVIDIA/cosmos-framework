# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline SFT admission from a successful training attempt after RL data have expired."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import pytest
from packaging.version import Version
from transformers import __version__ as transformers_version

from cosmos_framework.posttrain.data.agent.sft import export_sft
from cosmos_framework.posttrain.data.datasets.sft import JSONLSFTDataset
from cosmos_framework.posttrain.data.packer.sft import build_sft_packer
from cosmos_framework.posttrain.roles.rollout.serving.identity import tokenizer_files_digest
from cosmos_framework.posttrain.roles.rollout.serving.sft_export import SFT_TRACE_PROTOCOL, sft_segment, sft_trace
from cosmos_framework.posttrain.schema import SFTTarget
from cosmos_framework.posttrain.tests.helpers.sft_packer import local_tokenizer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _save(path: Path, payload: dict) -> dict:
    raw = json.dumps(payload).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}


def _publish(
    root: Path,
    *,
    result: dict | None = None,
    receipt: dict | None = None,
    purpose: str = "training",
    abort_reason: str | None = None,
    agent: str | None = "mini-swe-agent",
    order: list[str] | None = None,
    answer: str | list[dict] = "Fixed",
    observation: str = "run",
    duplicate_call: bool = False,
    split: bool = False,
    edit: Callable[[list[dict]], object] | None = None,
) -> Path:
    directory = root / "sft_trajectories" / "session"
    key = {"protocol": SFT_TRACE_PROTOCOL, "state": "SEALED", "session_id": directory.name, "complete": True}
    requests = [
        {
            "request_id": rid,
            "status": "completed",
            "segment_id": "segment",
            "finish_reason": reason,
            "started_at": index,
            "completed_at": index + 0.5,
            "output_tokens": 2,
            "media": [],
        }
        for index, (rid, reason) in enumerate((("inspect", "tool_calls"), ("reply", "stop")))
    ]
    metadata = {
        **({"agent": agent} if agent is not None else {}),
        "purpose": purpose,
        "resource_identity": {"tokenizer_sha256": tokenizer_files_digest(str(root.parent / "model"))},
    }
    prompt = [
        {"role": "user", "content": "Earlier task"},
        {"role": "assistant", "content": "Historical"},
        {"role": "user", "content": "Repair and test"},
    ]
    call = {"id": "run", "type": "function", "function": {"name": "check", "arguments": "{}"}}
    messages = [
        *prompt,
        {"role": "assistant", "content": "", "tool_calls": [call, call] if duplicate_call else [call]},
        {"role": "tool", "tool_call_id": observation, "content": "Passed"},
    ]
    segment = sft_segment(
        dict(
            segment_id="segment",
            parent_request_id=None,
            requests=order or ["inspect", "reply"],
            status="completed",
            split_reason="history_changed",
        ),
        {"messages": messages, "tools": [{"type": "function", "function": {"name": "check"}}]},
        {"role": "assistant", "content": answer},
        first_chat={"messages": prompt},
    )
    segments = [segment]
    if split:
        segment["messages"][-3]["tool_calls"][0]["function"]["arguments"] = {"flag": True}
        # End the first row at the call and replay it as history in the second.
        requests[1]["segment_id"] = "next"
        segments = [
            {**segment, "requests": ["inspect"], "messages": deepcopy(segment["messages"][:-2])},
            {**segment, "segment_id": "next", "requests": ["reply"]},
        ]
    if edit:
        edit(segments[-1]["messages"])
    ids = [item["segment_id"] for item in segments]
    trace = sft_trace({**key, "metadata": metadata, "segments": ids, "requests": requests})
    trace["abort_reason"] = abort_reason
    files = {"trace.json": _save(directory / "trace.json", trace)}
    for index, item in enumerate(segments):
        name = f"segments/{index:06d}.json"
        files[name] = _save(directory / name, item)
    handoff = {
        **key,
        "parts": ["sft"],
        "status": "saved",
        "attempts": 1,
        "directory": "sft_trajectories/session",
        "files": files,
        **(receipt or {}),
    }
    identity = {"unit_id": "repair", "attempt": 1, "identity_sha256": "a" * 64, "service_identity_sha256": "b" * 64}
    attempt = root / "state/attempts/attempt"
    outcome = {
        **identity,
        "status": "completed",
        "success": True,
        "primary_score": 1.0,
        "rewards": {"custom_score": 1.0},
        "artifact_complete": True,
        "session_id": directory.name,
        "trajectory": {"tq_uri": "sp://expired/rl"},
        "sft_trajectory": handoff,
        **(result or {}),
    }
    published = {"result.json": _save(attempt / "result.json", outcome)}
    _save(
        attempt / "manifest.json",
        {**identity, "protocol": "posttrain.agent-attempt.v5", "complete": True, "files": published},
    )
    return directory


def test_export_supervises_only_new_assistant_actions(tmp_path: Path) -> None:
    collection = tmp_path / "collection"
    tokenizer = local_tokenizer()
    model = tmp_path / "model"
    tokenizer.save_pretrained(model)
    _save(model / "config.json", {"model_type": "qwen2", "vocab_size": 1024})
    _publish(collection)
    output = tmp_path / "rows.jsonl"
    assert export_sft(collection, ["attempt"], model, output, primary_reward="custom_score") == 1
    row = JSONLSFTDataset(str(output))[0]
    assert row["supervise_last_k"] == 2
    with pytest.raises(FileExistsError):
        export_sft(collection, ["attempt"], model, output, primary_reward="custom_score")

    def add_parallel_call(messages: list[dict]) -> None:
        calls = messages[-3]["tool_calls"]
        calls.append({**calls[0], "id": "second"})
        messages.insert(-2, {"role": "tool", "tool_call_id": "second", "content": "OK"})

    _publish(collection, edit=add_parallel_call)
    assert export_sft(collection, ["attempt"], model, tmp_path / "parallel.jsonl", primary_reward="custom_score") == 1

    _publish(collection, split=True)
    split_out = tmp_path / "split.jsonl"
    assert export_sft(collection, ["attempt"], model, split_out, primary_reward="custom_score") == 2
    rows = JSONLSFTDataset(str(split_out))
    assert rows[0]["meta"]["split_segment"] is True
    assert rows[0]["messages"][-1] == rows[1]["messages"][-3]
    assert rows[0]["supervise_last_k"] == rows[1]["supervise_last_k"] == 1
    if Version(transformers_version) < Version("5.8.1"):
        # Legacy environments can read the exported rows. Packing requires Posttrain core.
        with pytest.raises(RuntimeError, match="SFT requires Transformers"):
            build_sft_packer(str(model), max_length=4096)
        return

    packer = build_sft_packer(str(model), max_length=4096)
    sample = packer.sft_process_sample(SFTTarget(**row))
    batch = packer.sft_collate_fn([sample], len(sample.input_ids))
    labels = batch["labels"][0]
    trained = tokenizer.decode(labels[labels != -100].tolist())
    rendered = tokenizer.decode(batch["input_ids"][0].tolist())
    assert "check" in trained and "Fixed" in trained
    for text in ("Historical", "Passed", "Repair and test"):
        assert text in rendered and text not in trained

    for index, target, history in ((0, "check", "Historical"), (1, "Fixed", "check")):
        part = rows[index]
        sample = packer.sft_process_sample(
            SFTTarget(messages=part["messages"], tools=part["tools"], supervise_last_k=part["supervise_last_k"])
        )
        labels = packer.sft_collate_fn([sample], len(sample.input_ids))["labels"][0]
        trained = tokenizer.decode(labels[labels != -100].tolist())
        assert target in trained and history not in trained and "Passed" not in trained


def test_export_refuses_unqualified_and_misordered_attempts(tmp_path: Path) -> None:
    collection = tmp_path / "collection"
    model = tmp_path / "model"
    _save(model / "tokenizer.json", {})
    output = tmp_path / "rows.jsonl"
    for change, match in (
        ({"result": {"primary_score": 0.0}}, "successful"),
        ({"result": {"attempt": 0}}, "attempt number"),
        ({"result": {"unit_id": "other"}}, "identity"),
        ({"receipt": {"session_id": "other"}}, "sealed"),
        ({"observation": "other"}, "tool response"),
        ({"duplicate_call": True}, "Duplicate tool call ID"),
        ({"result": {"sft_trajectory": None}}, "sealed"),
        ({"receipt": {"complete": False}}, "sealed"),
        ({"receipt": {"directory": "../session"}}, "directory"),
        ({"purpose": "evaluation"}, "training"),
        ({"result": {"purpose": "evaluation"}}, "successful"),
        ({"abort_reason": "cancelled"}, "completion mismatch"),
        ({"agent": None}, "training agent"),
        ({"agent": " "}, "training agent"),
        ({"agent": "dsh "}, "training agent"),
        ({"agent": "dsh"}, "attribution"),
        ({"order": ["reply", "inspect"]}, "request order"),
        ({"answer": "<|im_end|>"}, "delimiter"),
        ({"answer": [{"type": "image_url", "image_url": {"url": "external.png"}}]}, "text"),
    ):
        _publish(collection, **change)
        with pytest.raises(ValueError, match=match):
            export_sft(collection, ["attempt"], model, output, primary_reward="custom_score")
        assert not output.exists()

    # A verifier can publish a positive fallback score together with a failed grading flag.
    for change in (
        {"rewards": {"reward": 1.0, "grader_error": 1}},
        {"rewards": {"reward": 1.0, "infra_error": 1}},
        {"rewards": ["reward"]},
        {"rewards": None},
        {"rewards": {}},
        {"rewards": {"reward": 0.0}},
        {"rewards": {"reward": 0.0, "aux": 1.0}},
        {"rewards": {"aux": 1.0}},
        {"rewards": {"reward": 1.0, "aux": True}},
        {"rewards": {"reward": 1.0, "aux": "wrong"}},
        {"rewards": {"reward": 1.0, "aux": float("nan")}},
        {"rewards": {"reward": 1.0, "aux": float("inf")}},
        {"rewards": {"reward": 1.0, "grader_error": False}},
        {"primary_score": True},
        {"primary_score": 0.5},
        {"score_error": "trial_timeout"},
        {"execution_exception": {"exception_type": "TrialTimeoutError"}},
        {"harness_failure": {"kind": "dsh_runtime_failure"}},
    ):
        _publish(collection, result=change)
        with pytest.raises(ValueError, match="successful"):
            export_sft(collection, ["attempt"], model, output, primary_reward="reward")
        assert not output.exists()

    # Cleanup can time out after the verifier and the producer have committed a valid handover.
    _publish(collection, result={"cleanup_timeout": True, "rewards": {"reward": 1.0, "grader_error": 0}})
    with pytest.raises(ValueError, match="primary reward"):
        export_sft(collection, ["attempt"], model, output, primary_reward="")
    assert export_sft(collection, ["attempt"], model, tmp_path / "cleanup.jsonl", primary_reward="reward") == 1

    def change_arguments(messages: list[dict]) -> None:
        messages[-3]["tool_calls"][0]["function"]["arguments"] = {"flag": 1}

    for split, edit, reason in (
        (False, lambda m: m.insert(-2, {"role": "user", "content": "Wait"}), "Expected all tool responses"),
        (False, lambda m: m.insert(-2, m[-3]), "Expected all tool responses"),
        (False, lambda m: m.insert(1, {"role": "system", "content": "Late"}), "System message"),
        (True, lambda m: m.pop(-3), "tool call replay"),
        (True, change_arguments, "tool call replay"),
        (True, lambda m: m.insert(-1, {"role": "assistant", "content": "Old"}), "tool call replay"),
        (True, lambda m: m.pop(-2), "Expected all tool responses"),
    ):
        _publish(collection, split=split, edit=edit)
        with pytest.raises(ValueError, match=reason):
            export_sft(collection, ["attempt"], model, output, primary_reward="custom_score")
        assert not output.exists()


def test_export_checks_integrity_and_never_publishes_a_prefix(tmp_path: Path) -> None:
    collection = tmp_path / "collection"
    model = tmp_path / "model"
    _save(model / "tokenizer.json", {})
    output = tmp_path / "rows.jsonl"
    folder = _publish(collection)
    indirect = tmp_path / "indirect"
    indirect.symlink_to(folder, target_is_directory=True)
    for target in (folder, indirect, model):
        with pytest.raises(ValueError, match="outside"):
            export_sft(collection, ["attempt"], model, target / output.name, primary_reward="custom_score")
        assert not (target / output.name).exists()
    for name, match in (("attempt", "Duplicate"), ("../outside", "directory name")):
        with pytest.raises(ValueError, match=match):
            export_sft(collection, ["attempt", name], model, output, primary_reward="custom_score")
        assert not output.exists()
    manifest = collection / "state/attempts/attempt/manifest.json"
    original = manifest.read_bytes()
    _save(manifest, {**json.loads(original), "attempt": True})
    with pytest.raises(ValueError, match="attempt number"):
        export_sft(collection, ["attempt"], model, output, primary_reward="custom_score")
    manifest.write_bytes(original)
    _save(model / "tokenizer.json", {"revision": "changed"})
    with pytest.raises(ValueError, match="tokenizer"):
        export_sft(collection, ["attempt"], model, output, primary_reward="custom_score")
    _save(model / "tokenizer.json", {})
    for path in (
        folder / "trace.json",
        folder / "segments/000000.json",
        collection / "state/attempts/attempt/result.json",
    ):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="digest"):
            export_sft(collection, ["attempt"], model, output, primary_reward="custom_score")
        path.write_bytes(original)
    segment = folder / "segments/000000.json"
    segment.symlink_to(segment.rename(tmp_path / "elsewhere.json"))
    with pytest.raises(ValueError, match="symbolic links"):
        export_sft(collection, ["attempt"], model, output, primary_reward="custom_score")
    assert not output.exists()

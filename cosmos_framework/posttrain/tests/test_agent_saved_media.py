# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exported artifact paths are portable, while original client requests remain evidence that restores exactly."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest
from harbor.models.trajectories.trajectory import Trajectory

from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import restore, trajectory_reader
from cosmos_framework.posttrain.tests.helpers.agent_trace import ALL_PARTS, store_trajectory, validate_trace
from cosmos_framework.posttrain.tests.helpers.rollout_media_integrity import media_generation

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_saved_media_references_share_the_export_root_without_rewriting_requests(tmp_path: Path) -> None:
    session, original = media_generation(tmp_path / "runtime-media")
    retained_inputs = copy.deepcopy(session.inputs)

    async def export() -> Path:
        await session.seal()
        return await store_trajectory(session, ALL_PARTS, tmp_path / "saved")

    saved = asyncio.run(export())
    trace, segments = validate_trace(saved)
    atif = Trajectory.model_validate_json((saved / "atif.json").read_text()).model_dump(mode="json")
    request = trace["requests"][0]
    captured = json.loads((saved / "requests" / request["request_id"] / "input.json").read_text())
    url = original["messages"][0]["content"][0]["image_url"]["url"]
    # The image is stored once, as its original; the request evidence refers to it and restores exactly.
    assert url.split(",", 1)[1] not in json.dumps(captured)
    assert url.split(",", 1)[1] not in (saved / "segments" / "000000.json").read_text()
    restored = restore(captured, trajectory_reader(saved))
    assert restored["client_request"] == original
    assert restored["chat"] == {"messages": original["messages"]}
    assert segments[request["segment_id"]]["messages"][0] == original["messages"][0]
    assert session.inputs == retained_inputs, "Export mutated in-memory original evidence"
    assert captured["media"] == request["media"]
    relocated = tmp_path / "relocated"
    saved.rename(relocated)
    shutil.rmtree(tmp_path / "runtime-media")
    processed = captured["features"]["kwargs_refs"]["image"]
    for artifact in [*captured["media"][0]["artifacts"].values(), *processed]:
        relative = artifact["path"]
        assert not Path(relative).is_absolute() and relative.startswith("media/")
        assert hashlib.sha256((relocated / relative).read_bytes()).hexdigest() == artifact["sha256"]
    native_image = atif["steps"][0]["message"][0]
    assert native_image["type"] == "image"
    assert native_image["source"]["path"] == captured["media"][0]["artifacts"]["original"]["path"]
    assert (relocated / native_image["source"]["path"]).is_file()
    asyncio.run(session.release())


def test_a_session_keeps_one_copy_of_each_resent_long_string() -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
    from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

    session = Session({"task_id": "intern"}, QwenBytes((0,)), "served")
    request = {
        "messages": [{"role": "user", "content": [{"image_url": {"url": "data:image/png;base64," + "A" * 4096}}]}]
    }
    first = session.intern(json.loads(json.dumps(request)))
    # Each request arrives as freshly parsed JSON; its equal long strings become the first request's objects.
    second = session.intern(json.loads(json.dumps(request)))
    assert first == second == request
    assert (
        second["messages"][0]["content"][0]["image_url"]["url"]
        is first["messages"][0]["content"][0]["image_url"]["url"]
    )
    asyncio.run(session.release())
    assert not session._strings

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exact single-turn adaptation from production Session evidence, without a model."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from cosmos_framework.posttrain.data.packer.agent import agent_request, single_turn_trajectory
from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole
from cosmos_framework.posttrain.roles.rollout.serving.processes import serving_tmpdir
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.schema import FINISH_REASON_KEY, ObsBundle
from cosmos_framework.posttrain.tests.helpers.agent_service import owned_role
from cosmos_framework.posttrain.tests.helpers.agent_session import record_generation
from cosmos_framework.posttrain.tests.helpers.agent_trace import store_trajectory
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_adaptation_uses_wire_tokens_and_rejects_corrupted_evidence(tmp_path: Path) -> None:
    obs = ObsBundle(id="observation", representations={"prompt": "Explain the observation."})
    identity = {"model": "local-model-path", "revision": "pinned"}
    # The Proxy stamps the committed version admitted at session creation; the packer hands it through.
    session = Session(
        {"task_id": obs.id, "resource_identity": identity, "weight_version": 7}, QwenBytes((0,)), "wire-input"
    )
    chunk = record_generation(session)

    async def handover() -> Path:
        await session.seal()
        return await store_trajectory(session, ("segments", "requests"), tmp_path / "trace")

    directory = asyncio.run(handover())
    trajectory = single_turn_trajectory(obs, directory)
    transition = trajectory.transitions[0]
    wire = chunk["choices"][0]
    assert trajectory.group_id == obs.id and trajectory.id == obs.id + "_k0"
    assert transition.action.tolist() == wire["token_ids"]
    assert transition.policy_info["prompt_ids"].tolist() == chunk["prompt_token_ids"]
    assert transition.policy_info["rollout_logprobs"] == [item["logprob"] for item in wire["logprobs"]["content"]]
    assert transition.policy_info["completion_text"] == wire["text"]
    assert transition.policy_info[FINISH_REASON_KEY] == wire["finish_reason"]
    assert transition.policy_info["serving_identity"] == identity
    assert transition.policy_info["weight_version"] == 7
    assert transition.done and not transition.truncated
    # Same real handover, one controlled corruption: re-encoding/guessing would conceal it.
    segment = directory / "segments/000000.json"
    value = json.loads(segment.read_text())
    value["token_ids"][-1] += 1
    segment.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="not aligned"):
        single_turn_trajectory(obs, directory)


def test_late_invalid_prompt_opens_no_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = [
        ObsBundle(id="first", representations={"prompt": "valid"}),
        ObsBundle(
            id="last",
            representations={
                "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]
            },
        ),
    ]

    def forbid(*args, **kwargs):
        pytest.fail("batch validation opened a session before rejecting the last prompt")

    with owned_role(tmp_path, monkeypatch) as (role, _):
        monkeypatch.setattr("cosmos_framework.posttrain.roles.rollout.agent.SessionClient", forbid)
        with pytest.raises(ValueError, match="text/images"):
            role.generate(prompts)
    role.close()


@pytest.mark.parametrize(
    ("tmpdir", "message"),
    [(None, "absolute TMPDIR"), ("relative/scratch", "absolute TMPDIR"), ("/tmp/agent-run", "is under /tmp")],
)
def test_serving_refuses_an_unusable_tmpdir_before_starting_a_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tmpdir: str | None, message: str
) -> None:
    (tmp_path / "image.sqsh").write_bytes(b"placeholder")
    (tmp_path / "model").mkdir()
    service = tmp_path / "service.json"
    runtime = {"image": str(tmp_path / "image.sqsh"), "model_path": str(tmp_path / "model")}
    proxy = {"model": "model", "output_dir": str(tmp_path / "out")}
    service.write_text(json.dumps({"proxy": proxy, "runtime": runtime}))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    if tmpdir is None:
        monkeypatch.delenv("TMPDIR", raising=False)
    else:
        monkeypatch.setenv("TMPDIR", tmpdir)
    role = AgentRolloutRole(str(service))
    role.prepare_service("tmpdir-validation")

    def forbid(*args, **kwargs):
        pytest.fail("serving started with an unusable TMPDIR")

    monkeypatch.setattr("cosmos_framework.posttrain.roles.rollout.agent.subprocess.Popen", forbid)
    with pytest.raises(ValueError, match=message):
        role.start([role.describe_worker()])
    assert role.process is None
    monkeypatch.setenv("TMPDIR", "/agent-run/runtime/tmp")
    assert serving_tmpdir(1) == Path("/agent-run/runtime/tmp/serving-1")


def test_image_messages_are_preserved_without_mutation() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
            ],
        }
    ]
    obs = ObsBundle(id="image", representations={"messages": messages})
    request = agent_request(obs, "model", {})
    assert request["messages"] == messages and request["messages"] is not messages
    request["messages"][0]["content"][0]["text"] = "changed"
    assert messages[0]["content"][0]["text"] == "Read this"

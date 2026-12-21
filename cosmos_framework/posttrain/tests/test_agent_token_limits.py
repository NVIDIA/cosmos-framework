# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Nullable client aliases must not erase an explicit output-token budget."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.protocols import normalize_request
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"max_tokens": 16}, 16),
        ({"max_tokens": 16, "max_completion_tokens": None}, 16),
        ({"max_tokens": 16, "max_completion_tokens": 7}, 7),
        ({"max_tokens": None, "max_completion_tokens": 7}, 7),
        ({"max_tokens": None, "max_completion_tokens": None}, None),
        ({"max_tokens": 16, "max_completion_tokens": 0}, 0),
        ({"max_tokens": 16, "max_completion_tokens": False}, False),
        ({"max_tokens": 16, "max_completion_tokens": -1}, -1),
    ],
)
def test_nullable_chat_limit_keeps_precedence_and_invalid_values(limits: dict, expected: object) -> None:
    payload = {"model": "fixture", "messages": [{"role": "user", "content": "Reply briefly."}], **limits}
    actual = normalize_request("chat", payload).chat.get("max_tokens")
    assert actual == expected and type(actual) is type(expected)


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"max_tokens": 16}, 16),
        ({"max_tokens": 16, "max_completion_tokens": None}, 16),
        ({"max_tokens": 16, "max_completion_tokens": 7}, 7),
        ({"max_tokens": None, "max_completion_tokens": None}, 32768),
        ({"max_tokens": 16, "max_completion_tokens": 0}, None),
        ({"max_tokens": 16, "max_completion_tokens": False}, None),
        ({"max_tokens": 16, "max_completion_tokens": -1}, None),
    ],
)
def test_public_proxy_forwards_the_explicit_budget_or_rejects_it(
    agent_model: AgentModel, tmp_path: Path, streaming: bool, limits: dict, expected: int | None
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text = "OK."
            session_id, headers = await harness.open()
            body = {**request_body("chat", stream=streaming), **limits}
            response = await harness.client.post("/v1/chat/completions", json=body, headers=headers)
            if expected is None:
                assert response.status_code == 400 and "positive integer" in response.text
                assert not harness.requests
            else:
                response.raise_for_status()
                assert len(harness.requests) == 1
                assert harness.requests[0]["sampling_params"]["max_tokens"] == expected
            summary = await harness.summary(session_id)
            assert summary["inflight"] == []
            assert summary["rejected_requests"] == (1 if expected is None else 0)
            await harness.action(session_id, "seal")
            await harness.action(session_id, "release")

    asyncio.run(run())

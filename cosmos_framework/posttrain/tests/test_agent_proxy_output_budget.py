# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A request whose own max_tokens passes the context left: refused by default, given the rest with
``serving.clamp_output_budget``; a prompt that fills the context is refused either way."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]

CONTEXT = 4096


async def _send(harness, budget: int):
    _, headers = await harness.open()
    return await harness.client.post(
        "/v1/messages", json=request_body("anthropic", stream=False, budget=budget), headers=headers
    )


@pytest.mark.parametrize("clamp", [False, True])
def test_an_over_budget_request_is_refused_unless_clamped(agent_model: AgentModel, tmp_path: Path, clamp: bool) -> None:
    async def run() -> None:
        async with proxy_harness(
            agent_model, tmp_path, clamp_output_budget=clamp, max_model_len=CONTEXT, max_tokens=CONTEXT - 1
        ) as harness:
            # Within the served output budget, past the context its prompt leaves.
            response = await _send(harness, budget=CONTEXT - 1)
            if not clamp:
                assert response.status_code == 400 and "maximum context length" in response.text
                assert not harness.requests
                return
            response.raise_for_status()
            (sent,) = harness.requests
            assert sent["sampling_params"]["max_tokens"] == CONTEXT - len(sent["token_ids"]) > 0

    asyncio.run(run())


def test_a_request_within_the_context_keeps_its_budget(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(
            agent_model, tmp_path, clamp_output_budget=True, max_model_len=CONTEXT, max_tokens=CONTEXT - 1
        ) as harness:
            (await _send(harness, budget=64)).raise_for_status()
            assert harness.requests[0]["sampling_params"]["max_tokens"] == 64

    asyncio.run(run())


def test_a_prompt_that_fills_the_context_is_refused_even_when_clamped(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        # The request's rendered prompt (its tool schema alone) is longer than this context.
        async with proxy_harness(
            agent_model, tmp_path, clamp_output_budget=True, max_model_len=32, max_tokens=16
        ) as harness:
            response = await _send(harness, budget=8)
            assert response.status_code == 400 and "maximum context length" in response.text
            assert not harness.requests

    asyncio.run(run())

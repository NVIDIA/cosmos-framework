# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Routing-recording serving: the Proxy asks each generation for the routing of the positions its segment has not
covered, records the Engine's routed experts once as ``routing/<request id>.npy``, and refuses engines that disagree
with it on returning them."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_a_routing_session_records_each_generation_routing_once(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> tuple[dict, list[dict], list[np.ndarray]]:
        async with proxy_harness(agent_model, tmp_path, routed_experts=True) as harness:
            session_id, headers = await harness.open()
            body = request_body("chat", stream=False)
            (await harness.client.post("/v1/chat/completions", json=body, headers=headers)).raise_for_status()
            follow = {
                **body,
                "messages": [
                    *body["messages"],
                    {"role": "assistant", "content": harness.text},
                    {"role": "user", "content": "Again."},
                ],
            }
            (await harness.client.post("/v1/chat/completions", json=follow, headers=headers)).raise_for_status()
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id, ("segments", "requests", "routing"))
            return files, harness.requests, harness.routing

    files, sent, routing = asyncio.run(run())
    records = files["trace.json"]["requests"]
    assert files["trace.json"]["routed_experts"] is True
    assert [record["split_reason"] for record in records] == ["initial", "append"]
    # The continuation asks for the routing from the first generation's last sampled token on.
    first = len(sent[0]["token_ids"]) + len(records[0]["output_token_ids"]) - 1
    assert [request["sampling_params"]["routed_experts_prompt_start"] for request in sent] == [0, first]
    segment = files["segments/000000.json"]
    assert [(piece["start"], piece["rows"]) for piece in segment["routing"]] == [(0, first), (first, len(routing[1]))]
    assert sum(len(array) for array in routing) == len(segment["token_ids"]) - 1
    for record, array in zip(records, routing, strict=True):
        assert np.array_equal(files[f"routing/{record['request_id']}.npy"], array)
        # The wire evidence names where the routing went instead of holding a second copy.
        chunks = [json.loads(line) for line in files[f"requests/{record['request_id']}/chunks.jsonl"].splitlines()]
        carried = [
            choice["routed_experts"] for chunk in chunks for choice in chunk["choices"] if "routed_experts" in choice
        ]
        assert carried == [{"recorded_as": f"routing/{record['request_id']}.npy"}]


@pytest.mark.parametrize(("records", "returns"), [(True, False), (False, True)])
def test_serving_refuses_engines_that_disagree_on_returning_routing(
    agent_model: AgentModel, tmp_path: Path, records: bool, returns: bool
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path, routed_experts=records, engine_routed_experts=returns):
            pass

    with pytest.raises(ValueError, match=f"the engines return routed experts: {returns}"):
        asyncio.run(run())

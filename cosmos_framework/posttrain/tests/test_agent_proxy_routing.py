# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Routing-recording serving: the Proxy asks each generation for the routing of the positions its segment has not
covered, records the Engine's routed experts once as ``routing/<request id>.npy``, and refuses engines that disagree
with it on returning them."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.types import DIRECT_AGENT
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_native_placement_counts_real_calls_and_keeps_one_generation_owner(
    agent_model: AgentModel, tmp_path: Path
) -> None:
    async def run() -> None:
        config = {
            "multi_turn_session_routing": "least_load",
            "weight_update_mode": "retract",
            "max_weight_version_span": 1,
        }
        async with proxy_harness(
            agent_model, tmp_path, engines=2, serving=config, weight_updates=True, routed_experts=True
        ) as harness:
            await harness.publish(3)
            proxy = harness.app.state.proxy
            load = proxy.load_tracker
            path = "/v1/chat/completions"
            with pytest.raises(httpx.HTTPStatusError, match="400"):
                await harness.open("training", generation_engine_idx=1)
            sid, headers = await harness.open("training")
            session = proxy.sessions[sid]
            assert session.generation_engine_idx is None
            # Keep the first engine (also the router) busy. Both first calls must reach engine 1.
            load.reserve_generation(replica=0)
            harness.hold = asyncio.Event()
            calls = []
            for stream in (True, False):
                body = request_body("chat", stream=stream)
                body["messages"][0]["content"] += f" Stream: {stream}"
                calls.append(asyncio.create_task(harness.client.post(path, json=body, headers=headers)))
            try:
                async with asyncio.timeout(10):
                    while len(harness.requests) < 2:
                        await asyncio.sleep(0.01)
                assert session.generation_engine_idx == 1 and load.generation_snapshot()[1].active == 2
            finally:
                harness.hold.set()
            for result in await asyncio.gather(*calls):
                result.raise_for_status()
            load.finish_generation(0, started=False)
            idle = load.generation_snapshot()[1]
            assert (idle.active, idle.pending, idle.idle) == (0, 0, 1)
            # Switch weights and reverse the load. A continuation stays on its original engine.
            await harness.publish(4)
            load.reserve_generation(replica=1)
            body = request_body("chat", stream=False)
            body["messages"][0]["content"] += " Stream: False"
            body["messages"].extend(
                [{"role": "assistant", "content": harness.text}, {"role": "user", "content": "Again."}]
            )
            (await harness.client.post(path, json=body, headers=headers)).raise_for_status()
            load.finish_generation(1, started=False)
            records = list(session.requests.values())
            assert [r["worker_id"] for r in records] == [proxy.pool.worker_id_for_url(proxy.pool.urls[1])] * 3
            assert [r["weight_version_spans"][0]["weight_version"] for r in records] == [3, 3, 4]
            await harness.publish(5)
            refused = await harness.client.post(path, json=body, headers=headers)
            assert refused.status_code == 400 and refused.json()["error"]["reason"] == "staleness_aborted"
            assert len(harness.requests) == 3 and session.generation_engine_idx is None
            for purpose, options in (("evaluation", {}), ("training", {"agent": DIRECT_AGENT})):
                other, credentials = await harness.open(purpose, **options)
                (await harness.client.post(path, json=body, headers=credentials)).raise_for_status()
                (record,) = proxy.sessions[other].requests.values()
                assert record["worker_id"] == proxy.pool.worker_id_for_url(proxy.config.router_url)
                assert proxy.sessions[other].generation_engine_idx is None
                await harness.action(other, "seal")
            assert all((e.active, e.pending, e.idle) == (0, 0, 0) for e in load.generation_snapshot())

    asyncio.run(run())


def test_native_evaluation_placement_is_independent(
    agent_model: AgentModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        for engines, training in ((2, "consistent_hash"), (2, "least_load"), (1, "least_load")):
            serving = {"multi_turn_session_routing": training, "multi_turn_eval_session_routing": "least_load"}
            async with proxy_harness(
                agent_model, tmp_path / f"{engines}-{training}", engines=engines, serving=serving
            ) as harness:
                proxy = harness.app.state.proxy
                with pytest.raises(httpx.HTTPStatusError, match="400"):
                    await harness.open("evaluation", multi_turn_eval_session_routing="consistent_hash")
                # The first engine also serves as the router. A charged slot there makes the
                # second engine the unique choice for any load-aware generation.
                if engines > 1:
                    proxy.load_tracker.reserve_generation(replica=0)
                else:
                    assert proxy.load_tracker is None
                for purpose, options, use_load in (
                    ("evaluation", {}, True),
                    ("training", {}, training == "least_load"),
                    ("evaluation", {"agent": DIRECT_AGENT}, False),
                    ("training", {"agent": DIRECT_AGENT, "rollout_replica": engines - 1}, False),
                ):
                    sid, headers = await harness.open(purpose, **options)
                    session = proxy.sessions[sid]
                    response = await harness.client.post(
                        "/v1/chat/completions", json=request_body("chat", stream=False), headers=headers
                    )
                    response.raise_for_status()
                    binding = 1 if engines > 1 and use_load else None
                    assert session.generation_engine_idx == binding
                    target = options.get("rollout_replica", binding or 0)
                    (record,) = session.requests.values()
                    assert record["worker_id"] == proxy.pool.worker_id_for_url(proxy.pool.urls[target])
                    await harness.action(sid, "release")
                if engines > 1:
                    proxy.load_tracker.finish_generation(0, started=False)
                    assert all(e.pending == e.active == e.idle == 0 for e in proxy.load_tracker.generation_snapshot())

        # A single metrics scrape feeds both placement policies. Their counters have independent lifetimes.
        serving = {"direct_group_affinity": True, "multi_turn_eval_session_routing": "least_load"}
        async with proxy_harness(agent_model, tmp_path / "direct", engines=2, serving=serving) as harness:
            proxy = harness.app.state.proxy
            load = proxy.load_tracker
            assert proxy.metrics_client is not None
            original_get = proxy.metrics_client.get

            async def read_metrics(url: str, **kwargs: object) -> httpx.Response:
                if url.endswith("/metrics"):
                    kv = 0.95 if url.startswith(proxy.pool.urls[0] + "/") else 0.05
                    return httpx.Response(200, text=f"vllm:kv_cache_usage_perc {kv}\n")
                return await original_get(url, **kwargs)

            monkeypatch.setattr(proxy.metrics_client, "get", read_metrics)
            async with asyncio.timeout(6):
                while not load.snapshot()[2]:
                    await asyncio.sleep(0.02)
            assert load.snapshot()[1] == [0.95, 0.05]
            assert [row.kv for row in load.generation_snapshot()] == [0.95, 0.05]
            group = "a" * 32
            assert await proxy.direct_groups.acquire(group, siblings=4) == 1
            sid, headers = await harness.open("evaluation")
            result = await harness.client.post(
                "/v1/chat/completions", json=request_body("chat", stream=False), headers=headers
            )
            result.raise_for_status()
            assert proxy.sessions[sid].generation_engine_idx == 1
            await harness.action(sid, "release")
            assert load.snapshot()[0] == [0, 4]
            proxy.direct_groups.release(group)
            assert load.snapshot()[0] == [0, 0]
            assert all(e.pending == e.active == e.idle == 0 for e in load.generation_snapshot())

    asyncio.run(run())


def test_native_placement_releases_failed_streams_and_aborted_sessions(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(
            agent_model, tmp_path, engines=2, serving={"multi_turn_session_routing": "least_load"}
        ) as harness:
            proxy = harness.app.state.proxy
            sid, headers = await harness.open("training")
            path = "/v1/chat/completions"
            body = request_body("chat", stream=True)
            harness.reject = (503, {"error": {"message": "engine unavailable"}})
            assert (await harness.client.post(path, json=body, headers=headers)).status_code == 503
            idx = proxy.sessions[sid].generation_engine_idx
            assert idx is not None
            idle = proxy.load_tracker.generation_snapshot()[idx]
            assert (idle.active, idle.pending, idle.idle) == (0, 0, 1)
            assert proxy.pool.urls[idx] in proxy.pool.suspended
            harness.reject = None
            # A new session avoids the broken endpoint. The old session may
            # requalify its owner but must never be silently moved.
            fresh_id, fresh_headers = await harness.open("training")
            response = await harness.client.post(path, json=request_body("chat", stream=False), headers=fresh_headers)
            assert response.status_code == 200
            assert proxy.sessions[fresh_id].generation_engine_idx == 1 - idx
            await harness.action(fresh_id, "release")
            before = len(harness.requests)
            harness.accept = asyncio.Event()
            call = asyncio.create_task(harness.client.post(path, json=body, headers=headers))
            try:
                async with asyncio.timeout(10):
                    while len(harness.requests) == before:
                        await asyncio.sleep(0.01)
                assert proxy.load_tracker.generation_snapshot()[idx].active == 1
                await harness.action(sid, "abort")
                await harness.action(sid, "release")
            finally:
                harness.accept.set()
                await asyncio.gather(call, return_exceptions=True)
            assert len(harness.requests) == before + 1
            for engine in proxy.load_tracker.generation_snapshot():
                assert (engine.active, engine.pending, engine.idle) == (0, 0, 0)

    asyncio.run(run())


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

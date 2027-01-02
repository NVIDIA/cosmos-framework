# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Proxy routing, engine identity, and worker ownership of single-turn samples and prepared prompts."""

from __future__ import annotations

import asyncio
import errno
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, Request

from cosmos_framework.posttrain.roles.rollout.serving import engines as routing
from cosmos_framework.posttrain.roles.rollout.serving import identity
from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.engines import EnginePool
from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.identity import EXTENSION, STABLE_KEYS
from cosmos_framework.posttrain.roles.rollout.serving.prepared_prompt import (
    PreparedPromptMiddleware,
    PreparedPromptPool,
)
from cosmos_framework.posttrain.roles.rollout.serving.sampling import TRAINING_LOGPROBS_MODE, SingleTurnSamplingContract
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


class Engines:
    """Fake engines by host: identity, render; ``slow`` hosts time out on render, ``down`` on identity."""

    def __init__(self, hosts: list[str]) -> None:
        self.identities = {
            host: {
                "worker_id": host,
                "revision": "r",
                **{key: "same" for key in STABLE_KEYS if key not in ("revision", "extension")},
                "extension": EXTENSION,
            }
            for host in hosts
        }
        self.renders: list[str] = []
        self.slow: set[str] = set()
        self.down: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.url.path == "/v1/agent/identity":
            if host in self.down:
                raise httpx.ConnectTimeout("identity timed out", request=request)
            return httpx.Response(200, json=self.identities[host])
        assert request.url.path == "/v1/chat/completions/render"
        self.renders.append(host)
        if host in self.slow:
            raise httpx.ReadTimeout("render timed out", request=request)
        return httpx.Response(200, json={"token_ids": [1], "engine": host})

    def pool(self, hosts: list[str]) -> EnginePool:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        return EnginePool(client, tuple(f"http://{host}" for host in hosts), "r", 5.0)


def _request(images: int = 0) -> dict:
    return {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, *[IMAGE] * images]}]}


def test_new_sessions_take_engines_in_turn_and_keep_them() -> None:
    hosts = ["a", "b", "c"]
    engines = Engines(hosts)

    async def run() -> None:
        pool = engines.pool(hosts)
        await pool.start()
        for index in range(6):
            assert await pool.assign(f"s{index}")
        assert [pool.renderers[f"s{index}"] for index in range(6)] == [f"http://{h}" for h in hosts * 2]
        route = pool.route("s4")
        for _ in range(3):
            assert (await route.render(_request(images=2)))["engine"] == "b"
        assert engines.renders == ["b", "b", "b"]
        assert [attempt["engine"] for attempt in route.renders] == ["http://b"] * 3
        assert all(a["media_parts"] == 2 and a["finished_at"] >= a["started_at"] for a in route.renders)

    asyncio.run(run())


def test_a_timed_out_render_moves_the_session_once_and_suspends_its_engine() -> None:
    hosts = ["a", "b", "c"]
    engines = Engines(hosts)
    engines.slow.add("a")

    async def run() -> None:
        pool = engines.pool(hosts)
        await pool.start()
        assert await pool.assign("s")
        route = pool.route("s")
        assert (await route.render(_request()))["engine"] == "b"
        assert engines.renders == ["a", "b"]
        assert [(a["engine"], a.get("error")) for a in route.renders] == [("http://a", "timeout"), ("http://b", None)]
        # The session stays on its new engine; the suspended engine takes no session until it qualifies again.
        assert pool.renderers["s"] == "http://b" and pool.suspended == {"http://a"}
        engines.down.add("a")
        assert await pool.assign("t") and await pool.assign("u")
        assert (pool.renderers["t"], pool.renderers["u"]) == ("http://c", "http://b")
        engines.down.discard("a")
        assert await pool.assign("v") and await pool.assign("w")
        assert (pool.renderers["v"], pool.renderers["w"]) == ("http://c", "http://a") and not pool.suspended

    asyncio.run(run())


def test_recovery_probe_survives_waiter_cancellation_and_stops_on_shutdown() -> None:
    async def run() -> None:
        engines = Engines(["a", "b"])
        entered, release = asyncio.Event(), asyncio.Event()
        probes: list[str] = []

        async def identity_check(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v1/agent/identity"
            probes.append(request.url.host)
            entered.set()
            await release.wait()
            return engines(request)

        async with (
            asyncio.timeout(2),
            httpx.AsyncClient(transport=httpx.MockTransport(engines)) as data,
            httpx.AsyncClient(transport=httpx.MockTransport(identity_check)) as health,
        ):
            pool = EnginePool(data, ("http://a", "http://b"), "r", 5, health_client=health)
            release.set()
            await pool.start()
            assert probes == ["a", "b"]
            release.clear()
            entered.clear()
            pool.suspend(pool.urls[0])
            first = asyncio.create_task(pool.qualified_url(0))
            await entered.wait()
            second = asyncio.create_task(pool.assign("s", replica=0))
            await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert await pool.healthy_indices() == [1]
            release.set()
            assert await second and probes == ["a", "b", "a"]
            assert (await pool.route("s").render(_request()))["engine"] == "a"

            release.clear()
            entered.clear()
            pool.suspend(pool.urls[0])
            pending = asyncio.create_task(pool.qualified_url(0))
            await entered.wait()
            await pool.close()
            with pytest.raises(asyncio.CancelledError):
                await pending

    asyncio.run(run())


def test_concurrent_renders_timing_out_on_one_engine_move_the_session_once() -> None:
    """A continuation's two renders both time out on its engine: the first moves the session and suspends that
    engine, the second follows the move instead of suspending the engine the session moved to."""
    hosts = ["a", "b"]
    engines = Engines(hosts)
    engines.slow.add("a")

    async def run() -> None:
        both = asyncio.Event()
        waiting: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            # Both renders reach the slow engine before either times out.
            if request.url.path == "/v1/chat/completions/render" and request.url.host == "a":
                waiting.append(request)
                if len(waiting) == 2:
                    both.set()
                await both.wait()
            return engines(request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pool = EnginePool(client, ("http://a", "http://b"), "r", 5.0)
        await pool.start()
        assert await pool.assign("s")
        route = pool.route("s")
        results = await asyncio.gather(route.render(_request()), route.render(_request(images=1)))
        assert [result["engine"] for result in results] == ["b", "b"]
        assert sorted(engines.renders) == ["a", "a", "b", "b"]
        assert pool.renderers["s"] == "http://b" and pool.suspended == {"http://a"}

    asyncio.run(run())


def test_render_transients_share_a_bounded_budget_and_keep_tq_headers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import _render_route
    from cosmos_framework.posttrain.tests.helpers.trajectory_handover import handover_session

    monkeypatch.setattr(routing, "_RENDER_RETRY_DELAYS", (0.0,) * len(routing._RENDER_RETRY_DELAYS))

    async def run() -> None:
        engines = Engines(["a", "b"])
        failures: list[int | httpx.HTTPError] = []
        bodies: list[bytes] = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/render"):
                assert request.headers[routing.HEADER] == "collection"
                assert request.headers[routing.SFT_HEADER] == "1"
                assert request.headers[routing.DECODED_HEADER] == "1"
                bodies.append(request.content)
                if failures:
                    fault = failures.pop(0)
                    if isinstance(fault, httpx.HTTPError):
                        raise fault from ConnectionResetError(errno.ECONNRESET, "private detail")
                    return httpx.Response(fault, text="private response")
            return engines(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            pool = EnginePool(client, ("http://a", "http://b"), "r", 5)
            await pool.start()
            assert await pool.assign("session")
            session = handover_session(
                {"purpose": "training", "tq_collection": "collection", "tq_sft": True, "rl_decoded_images": True},
                session_id="session",
            )
            route = _render_route(pool, session, generation=True)
            failures.extend([httpx.ReadError(""), 429, 502])
            assert (await route.render(_request(images=1)))["engine"] == "a"
            assert len(bodies) == 4 and len(set(bodies)) == 1
            assert [a.get("status") for a in route.renders] == [None, 429, 502, None]
            assert "ReadError/ConnectionResetError" in caplog.text and f"errno={errno.ECONNRESET}" in caplog.text
            assert "session=session renderer=a attempt=3" in caplog.text and "retries=3" in caplog.text
            assert "private" not in caplog.text and "base64" not in caplog.text

            # A timeout can move the session but cannot reset the transient retry count.
            failures.extend([500, httpx.ReadTimeout(""), 503, 504])
            with pytest.raises(httpx.HTTPStatusError) as caught:
                await route.render(_request())
            assert caught.value.response.status_code == 504 and len(bodies) == 8
            assert pool.renderers["session"] == "http://b"
            failures.append(400)
            with pytest.raises(httpx.HTTPStatusError) as caught:
                await route.render(_request())
            assert caught.value.response.status_code == 400 and len(bodies) == 9

            # No request reached b. Retry locally without suspending b or moving the session.
            failures.append(httpx.PoolTimeout("render pool full"))
            assert (await route.render(_request()))["engine"] == "b"
            assert pool.suspended == {"http://a"} and route.renders[-2]["error"] == "PoolTimeout"

            # The total deadline covers even a transport that never answers.
            async def stalled(request: httpx.Request) -> httpx.Response:
                await asyncio.Future()
                raise AssertionError("unexpected response")

            async with httpx.AsyncClient(transport=httpx.MockTransport(stalled)) as blocked:
                pool.client = blocked
                pool.render_timeout = 0.01
                with pytest.raises(httpx.ReadTimeout, match="deadline"):
                    await asyncio.wait_for(route.render(_request()), 1)
                assert "Render deadline exceeded proxy=0 session=session renderer=b" in caplog.text

    asyncio.run(run())


def test_a_second_timeout_fails_the_request() -> None:
    hosts = ["a", "b", "c"]
    engines = Engines(hosts)
    engines.slow.update({"a", "b"})

    async def run() -> None:
        pool = engines.pool(hosts)
        await pool.start()
        assert await pool.assign("s")
        route = pool.route("s")
        with pytest.raises(httpx.TimeoutException):
            await route.render(_request())
        assert engines.renders == ["a", "b"]

    asyncio.run(run())


def test_a_lone_engine_timeout_is_the_request_failure() -> None:
    engines = Engines(["a"])
    engines.slow.add("a")

    async def run() -> None:
        pool = engines.pool(["a"])
        await pool.start()
        assert await pool.assign("s")
        with pytest.raises(httpx.TimeoutException):
            await pool.route("s").render(_request())
        assert engines.renders == ["a"]
        # Once it passes the identity check again, the engine takes sessions again.
        engines.slow.clear()
        assert await pool.assign("t") and pool.renderers["t"] == "http://a"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("chat_template_sha256", "other", "different model, template"),
        ("processor_config_sha256", "other", "different model, template"),
        ("vision_tokens", "other", "different model, template"),
        ("extension", "agent-token-trace-v4", "requires agent-token-trace-v5"),
        ("return_routed_experts", True, "different model, template"),
        ("revision", "old", "revision does not match"),
    ],
)
def test_a_pool_with_a_differing_engine_is_refused(key: str, value: str, message: str) -> None:
    engines = Engines(["a", "b"])
    engines.identities["b"][key] = value
    with pytest.raises(ValueError, match=message):
        asyncio.run(engines.pool(["a", "b"]).start())


def _config(**values: object) -> ServingConfig:
    # Validation only: the output directory is never created.
    return ServingConfig(
        **{
            "model": "m",
            "revision": "r",
            "router_url": "http://router.invalid",
            "output_dir": "/nonexistent/proxy-output",
            "admin_token_file": "/nonexistent/admin.token",
            "worker_urls": ("http://engine.invalid",),
            **values,
        }
    )


def test_two_render_attempts_must_fit_one_request() -> None:
    assert _config(request_timeout=600.0, render_timeout=300.0).render_timeout == 300.0
    for render_timeout in (0.0, 300.5):
        with pytest.raises(ValueError, match="serving.render_timeout"):
            _config(request_timeout=600.0, render_timeout=render_timeout)
    with pytest.raises(ValueError, match="serving.worker_urls"):
        _config(worker_urls=())


def _engine(
    model: Path, template: str | None, tokenizer_template: str, *, routed_experts: bool = False
) -> tuple[object, object]:
    config = SimpleNamespace(
        model=str(model),
        revision="r",
        tokenizer=str(model),
        tokenizer_revision="r",
        dtype="torch.bfloat16",
        max_model_len=8,
        logprobs_mode="raw_logprobs",
        enable_return_routed_experts=routed_experts,
    )
    tokenizer = SimpleNamespace(chat_template=tokenizer_template)
    renderer = SimpleNamespace(get_tokenizer=lambda: tokenizer)
    return (
        SimpleNamespace(vllm_config=SimpleNamespace(model_config=config)),
        SimpleNamespace(online_renderer=SimpleNamespace(chat_template=template, renderer=renderer)),
    )


def test_engine_identity_digests_what_the_engine_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "fixture")
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer.json").write_text('{"vocab": 1}')
    (model / "preprocessor_config.json").write_text('{"patch_size": 16}')
    base = identity.engine_identity(*_engine(model, None, "tokenizer template"))
    assert base["extension"] == EXTENSION and set(STABLE_KEYS) <= set(base)
    # Whether the engine returns routed experts is part of what every engine of a service must agree on.
    assert base["return_routed_experts"] is False
    assert identity.engine_identity(*_engine(model, None, "tokenizer template", routed_experts=True))[
        "return_routed_experts"
    ]
    with monkeypatch.context() as patch:
        patch.setenv("POSTTRAIN_R3_TARGET_GROUP", "1")
        patch.setenv("POSTTRAIN_R3_SKIP_DECODE", "0")
        patch.setenv("POSTTRAIN_R3_NUMA", "0")
        recorded = identity.engine_identity(*_engine(model, None, "template", routed_experts=True))
        assert recorded["r3_optimizations"] == {
            "r3_snapshot_target_group_only": True,
            "r3_skip_decode_snapshot": False,
            "engine_core_numa_affinity": False,
        }
    # The family's --chat-template is what renders; otherwise the tokenizer's own.
    assert (
        identity.engine_identity(*_engine(model, None, "other"))["chat_template_sha256"] != base["chat_template_sha256"]
    )
    assert (
        identity.engine_identity(*_engine(model, "family template", "tokenizer template"))["chat_template_sha256"]
        != base["chat_template_sha256"]
    )
    (model / "tokenizer.json").write_text('{"vocab": 2}')
    changed = identity.engine_identity(*_engine(model, None, "tokenizer template"))
    assert changed["tokenizer_sha256"] != base["tokenizer_sha256"]
    assert changed["processor_config_sha256"] == base["processor_config_sha256"]
    (model / "preprocessor_config.json").write_text('{"patch_size": 14}')
    assert (
        identity.engine_identity(*_engine(model, None, "tokenizer template"))["processor_config_sha256"]
        != base["processor_config_sha256"]
    )
    with pytest.raises(ValueError, match="local directory"):
        identity.engine_identity(*_engine(tmp_path / "missing", None, "tokenizer template"))


def test_sessions_render_on_their_own_engines_through_the_public_proxy(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> list[dict]:
        async with proxy_harness(agent_model, tmp_path, engines=3) as harness:
            traces = []
            for _ in range(3):
                session_id, headers = await harness.open()
                body = request_body("chat", stream=False)
                for _ in range(2):
                    response = await harness.client.post("/v1/chat/completions", json=body, headers=headers)
                    assert response.status_code == 200, response.text
                    reply = response.json()["choices"][0]["message"]
                    body["messages"] = [
                        *body["messages"],
                        {key: value for key, value in reply.items() if value is not None},
                        {"role": "user", "content": "Next."},
                    ]
                await harness.action(session_id, "seal")
                traces.append((await harness.trajectory(session_id, parts=("segments", "requests")))["trace.json"])
            assert len(harness.renders) == sum(len(r["renders"]) for t in traces for r in t["requests"])
            return traces

    traces = asyncio.run(run())
    engines = []
    for trace in traces:
        used = {attempt["engine"] for record in trace["requests"] for attempt in record["renders"]}
        assert len(used) == 1  # a session keeps its engine
        engines.append(used.pop())
        for record in trace["requests"]:
            assert record["received_at"] <= record["renders"][0]["started_at"]
            assert record["renders"][-1]["finished_at"] <= record["prepare_finished_at"] <= record["started_at"]
            assert all("error" not in attempt and attempt["media_parts"] == 0 for attempt in record["renders"])
    assert len(set(engines)) == 3  # new sessions take the engines in turn


def test_training_retries_only_the_failed_render_before_each_generation(
    agent_model: AgentModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routing, "_RENDER_RETRY_DELAYS", (0.0,) * len(routing._RENDER_RETRY_DELAYS))

    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path, weight_updates=True) as harness:
            await harness.publish(4)
            path = "/v1/chat/completions"
            # Drop a render response after the engine has already prepared the prompt.
            lost: list[bytes] = []
            fail_next = False
            render_status: int | None = None

            async def lose_response(response: httpx.Response) -> None:
                nonlocal fail_next
                if response.request.url.path != path + "/render":
                    return
                if render_status is not None:
                    response.status_code = render_status
                if fail_next:
                    fail_next = False
                    lost.append(response.request.content)
                    raise httpx.ReadError("", request=response.request)

            harness.app.state.proxy.engines.event_hooks["response"].append(lose_response)
            for agent, turns in (("direct-generate", 1), ("regression", 2)):
                session, headers = await harness.open("training", agent=agent)
                body: dict = request_body("chat", stream=False)
                if agent == "direct-generate":
                    body.pop("tools")
                    body["tool_choice"] = "none"
                for turn in range(turns):
                    fail_next = turn == turns - 1
                    response = await harness.client.post(path, json=body, headers=headers)
                    assert response.status_code == 200, response.text
                    reply = response.json()["choices"][0]["message"]
                    body["messages"] = [
                        *body["messages"],
                        {key: value for key, value in reply.items() if value is not None},
                        {"role": "user", "content": "Next."},
                    ]
                assert (await harness.action(session, "seal"))["requests"] == turns
                trace = (await harness.trajectory(session, parts=("segments", "requests")))["trace.json"]
                assert isinstance(trace, dict) and trace["complete"] and len(trace["requests"]) == turns
                assert [a.get("error") for a in trace["requests"][-1]["renders"]].count("ReadError") == 1
            assert len(lost) == 2 and len(harness.requests) == 3

            # Eval owns recovery, and a 502 from generation itself must not trigger another sample.
            _, headers = await harness.open("evaluation")
            fail_next = True
            response = await harness.client.post(path, json=request_body("chat", stream=False), headers=headers)
            assert response.status_code == 502 and response.json()["error"]["message"] == "ReadError"
            assert len(harness.requests) == 3
            _, headers = await harness.open("training")
            harness.reject = (502, {"error": {"message": "generation failed", "code": 502}})
            response = await harness.client.post(path, json=request_body("chat", stream=False), headers=headers)
            assert response.status_code == 502 and len(harness.requests) == 4

            # Exhausted renderer throttling must not count as an invalid prompt.
            render_status = 429
            before = len(harness.renders)
            session, headers = await harness.open("training")
            response = await harness.client.post(path, json=request_body("chat", stream=False), headers=headers)
            assert response.status_code == 429 and len(harness.renders) - before == 4
            summary = await harness.summary(session)
            assert summary["requests"] == summary["rejected_requests"] == 0 and not summary["inflight"]
            assert len(harness.requests) == 4

            # Only Direct Eval passes these transient statuses through for recovery on resume.
            for render_status in (408, 429):
                for agent in ("direct-generate", "regression"):
                    session, headers = await harness.open("evaluation", agent=agent)
                    before = len(harness.renders)
                    response = await harness.client.post(path, json=request_body("chat", stream=False), headers=headers)
                    direct = agent == "direct-generate"
                    assert response.status_code == (render_status if direct else 400)
                    assert len(harness.renders) == before + 1 and len(harness.requests) == 4
                    summary = await harness.summary(session)
                    assert summary["requests"] == summary["generated_tokens"] == summary["received_output_tokens"] == 0
                    assert summary["rejected_requests"] == int(not direct) and not summary["inflight"]

    asyncio.run(run())


def test_training_serving_refuses_an_engine_recording_other_logprobs() -> None:
    hosts = ["a", "b"]
    engines = Engines(hosts)
    client = httpx.AsyncClient(transport=httpx.MockTransport(engines))
    pool = EnginePool(client, tuple(f"http://{host}" for host in hosts), "r", 5.0, logprobs_mode=TRAINING_LOGPROBS_MODE)
    engines.identities["a"]["logprobs_mode"] = engines.identities["b"]["logprobs_mode"] = TRAINING_LOGPROBS_MODE
    asyncio.run(pool.start())
    # Raw logprobs are the temperature-1 distribution, not the one a training engine samples.
    engines.identities["b"]["logprobs_mode"] = "raw_logprobs"
    with pytest.raises(ValueError, match="engine http://b records 'raw_logprobs' logprobs, not 'processed_logprobs'"):
        asyncio.run(
            EnginePool(client, ("http://a", "http://b"), "r", 5.0, logprobs_mode=TRAINING_LOGPROBS_MODE).start()
        )


@pytest.mark.parametrize("routed", [False, True])
def test_inline_sample_keeps_its_original_observation_and_pinned_sampling_version(
    agent_model: AgentModel, tmp_path: Path, routed: bool
) -> None:
    from cosmos_framework.posttrain.data.packer.agent import served_single_turn_trajectory
    from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
    from cosmos_framework.posttrain.roles.rollout.serving.single_turn import _plan_draw
    from cosmos_framework.posttrain.schema import ObsBundle

    async def run() -> None:
        packer = DecoderOnlyLLMDataPacker()
        packer.tokenizer = agent_model.tokenizer
        prompt = "The answer is"
        obs = ObsBundle(id="one", representations={"prompt": prompt, "images": [], "reference": "answer"})
        sampling = {"temperature": 0.85, "top_p": 0.9}
        [(source, index, request)], _, _ = _plan_draw(
            "fixture", [obs], group=1, sampling=sampling, weight_version=4, chunks=None, rollout_packer=packer
        )
        async with proxy_harness(
            agent_model,
            tmp_path,
            model_family=f"{SingleTurn.__module__}:SingleTurn",
            engines=2,
            weight_updates=True,
            sampling=sampling,
            routed_experts=routed,
        ) as harness:
            await harness.publish(4)
            session, headers = await harness.open(
                "training", agent="single-turn-grpo", task_id=obs.id, sample_index=index, rollout_replica=1
            )
            response = await harness.client.post("/v1/posttrain/single_turn", headers=headers, json=request)
            sample = response.raise_for_status().json()
            evidence = harness.app.state.proxy.sessions[session].chunks[sample["request_id"]]
            assert {json.loads(line)["worker_id"] for line in evidence.splitlines()} == {"controlled-engine-1"}
            await harness.action(session, "discard")

            # Reward and the learner must see a complete row after the proxy releases the session.
            expected_ids = packer.tokenizer.encode(prompt, add_special_tokens=True)
            row = served_single_turn_trajectory(
                source,
                response.content,
                submitted_prompt_ids=expected_ids,
                sample_index=index,
                session_id=session,
                weight_version=4,
                sampling=SingleTurnSamplingContract.from_recipe(sampling),
                max_model_len=65536,
                expected_logprobs_mode="raw_logprobs",
            )
            (step,) = row.transitions
            assert step.obs is obs and step.recorded is None and step.policy_info["completion_text"] == harness.text
            assert step.policy_info["prompt_ids"].tolist() == expected_ids
            assert step.action.tolist() == packer.tokenizer.encode(harness.text, add_special_tokens=False)
            assert step.policy_info["rollout_logprobs"] == sample["output_logprobs"]
            assert step.policy_info["weight_version"] == 4
            if routed:
                assert step.policy_info["rollout_routed_experts"].tolist() == harness.routing[0].tolist()
            # With min_weight_version, a retract sample admitted at 3 that a publication split 3|4 trains at 4, as
            # read_episode admits a retract episode; a drained sample, or no window, keeps the exact rule.
            assert sample["weight_update_mode"] == "session_drain"
            tokens = len(sample["output_token_ids"])
            split = [
                {"start": 0, "end": 1, "weight_version": 3},
                {"start": 1, "end": tokens, "weight_version": 4},
            ]
            retracted = sample | {"weight_update_mode": "retract", "weight_version": 3, "weight_version_spans": split}

            def bind(payload: dict, min_weight_version: int | None) -> object:
                return served_single_turn_trajectory(
                    source,
                    payload,
                    submitted_prompt_ids=expected_ids,
                    sample_index=index,
                    session_id=session,
                    weight_version=4,
                    sampling=SingleTurnSamplingContract.from_recipe(sampling),
                    max_model_len=65536,
                    expected_logprobs_mode="raw_logprobs",
                    min_weight_version=min_weight_version,
                )

            (step,) = bind(retracted, 3).transitions
            assert step.policy_info["weight_version"] == 4 and step.policy_info["weight_version_spans"] == split
            for payload, min_weight_version, reason in (
                (retracted, None, "admitted under weight version 3, expected 4"),
                (retracted | {"weight_update_mode": "session_drain"}, 3, "admitted under weight version 3, expected 4"),
                (retracted, 4, r"admitted under weight version 3, outside \[4, 4\]"),
            ):
                with pytest.raises(ValueError, match=reason):
                    bind(payload, min_weight_version)
            # Harbor owns its evaluation temperature. This private endpoint preserves the recipe's held-out request.
            validation, headers = await harness.open(
                "evaluation", agent="single-turn-grpo", task_id=obs.id, sample_index=index
            )
            reply = await harness.client.post(
                "/v1/posttrain/single_turn", headers=headers, json=request | {"temperature": 0.0}
            )
            assert reply.raise_for_status().json()["effective_sampling"]["temperature"] == 0.0
            await harness.action(validation, "discard")

    asyncio.run(run())


@pytest.mark.parametrize("lost_after_render", [False, True])
def test_lost_upload_recovers_one_render_on_its_owner(lost_after_render: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_API_KEY", "private")

    async def run() -> None:
        renders: list[bytes] = []

        async def render(request: Request, *_: object) -> dict:
            renders.append(await request.body())
            return {"features": None, "prompt_token_ids": [42]}

        monkeypatch.setattr(PreparedPromptMiddleware, "_prepare", staticmethod(render))
        app = FastAPI()
        app.add_middleware(PreparedPromptMiddleware)
        engine = httpx.ASGITransport(app)
        requests: list[str] = []

        async def flaky(request: httpx.Request) -> httpx.Response:
            requests.append(request.method)
            if len(requests) == 1:
                if lost_after_render:
                    await (await engine.handle_async_request(request)).aclose()
                raise httpx.ReadError("lost upload response", request=request)
            reply = await engine.handle_async_request(request)
            if request.method == "DELETE" and requests.count("DELETE") == 1:
                await reply.aclose()
                raise httpx.RemoteProtocolError("lost release acknowledgement", request=request)
            return reply

        headers = {"Authorization": "Bearer private"}
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(flaky), headers=headers) as proxy,
            httpx.AsyncClient(transport=engine, headers=headers) as direct,
        ):
            engines = EnginePool(proxy, ("http://worker",), "r", 1.0)
            engines.workers = {"owner": "http://worker"}
            pool = PreparedPromptPool(engines)
            key = uuid4().hex
            result = await pool.register(key, b"media")
            assert requests == (["PUT", "GET"] if lost_after_render else ["PUT", "GET", "PUT"])
            assert renders == [b"media"] and result.token_ids == [42]
            # A competing registration cannot revoke the worker's media while siblings still need it.
            url = "http://worker/v1/posttrain/prepared_prompts/" + key
            denied = await direct.delete(url, headers={"X-Posttrain-Prompt-Owner": uuid4().hex})
            assert denied.status_code == 409
            await pool.release(key)
            assert requests[-2:] == ["DELETE", "DELETE"]
            replacement = await pool.register(key, b"replacement")
            await pool.release(key, expected=result)
            assert pool.get(key) is replacement
            await pool.release(key)

    asyncio.run(run())

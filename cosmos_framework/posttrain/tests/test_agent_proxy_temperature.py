# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Every proxy session samples at its purpose's temperature, resolved when the service starts
(``serving/sampling.py``): ``training`` sessions at ``proxy.sampling.temperature`` (1.0 when unset), ``evaluation``
sessions at ``proxy.evaluation_sampling.temperature`` (the training one when unset), whatever the client names. Every
session names its purpose."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.types import ClientProtocol, JsonObject
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, ProxyHarness, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]

PATHS = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "anthropic": "/v1/messages"}
UNTRUNCATED = {"top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0}
# What clients name: nothing, greedy, another temperature (Claude Code names 1 in some conversations), malformed.
CLIENT_TEMPERATURES = (
    {},
    {"temperature": 0},
    {"temperature": 1},
    {"temperature": 1.3},
    {"temperature": True},
    {"temperature": "0.7"},
)


async def _sampled(harness: ProxyHarness, purpose: str, protocol: ClientProtocol, requested: JsonObject) -> JsonObject:
    """The chat request the proxy rendered for one client request of a fresh ``purpose`` session."""
    _, headers = await harness.open(purpose)
    body = {**request_body(protocol, stream=False), **requested}
    (await harness.client.post(PATHS[protocol], json=body, headers=headers)).raise_for_status()
    return harness.render_requests[-1]


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
def test_a_client_temperature_never_reaches_the_engine(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol
) -> None:
    async def run() -> None:
        sampling = {"temperature": 0.9, **UNTRUNCATED}
        async with proxy_harness(
            agent_model, tmp_path, weight_updates=True, sampling=sampling, evaluation_sampling={"temperature": 0.7}
        ) as harness:
            await harness.publish(0)
            for requested in CLIENT_TEMPERATURES:
                assert (await _sampled(harness, "training", protocol, requested))["temperature"] == 0.9, requested
                assert (await _sampled(harness, "evaluation", protocol, requested))["temperature"] == 0.7, requested

    asyncio.run(run())


@pytest.mark.parametrize(
    ("sampling", "evaluation_sampling", "training", "evaluation"),
    [
        pytest.param(UNTRUNCATED, None, 1.0, 1.0, id="defaults"),
        pytest.param({"temperature": 0.6, **UNTRUNCATED}, None, 0.6, 0.6, id="evaluation-inherits"),
        pytest.param({"temperature": 1.0, **UNTRUNCATED}, {"temperature": 0.7}, 1.0, 0.7, id="explicit"),
        pytest.param(UNTRUNCATED, {"top_p": 0.9}, 1.0, 1.0, id="evaluation-without-temperature"),
        pytest.param({"temperature": 1.0, **UNTRUNCATED}, {"temperature": 0}, 1.0, 0.0, id="greedy-evaluation"),
    ],
)
def test_each_purpose_samples_at_the_temperature_the_service_resolved(
    agent_model: AgentModel,
    tmp_path: Path,
    sampling: JsonObject,
    evaluation_sampling: JsonObject | None,
    training: float,
    evaluation: float,
) -> None:
    async def run() -> None:
        async with proxy_harness(
            agent_model, tmp_path, weight_updates=True, sampling=sampling, evaluation_sampling=evaluation_sampling
        ) as harness:
            await harness.publish(0)
            rendered = {"training": [], "evaluation": []}
            # Interleaved, so an evaluation is followed by training on the same service.
            for requested in CLIENT_TEMPERATURES:
                for purpose in rendered:
                    rendered[purpose].append(await _sampled(harness, purpose, "anthropic", requested))
            assert {chat["temperature"] for chat in rendered["training"]} == {training}
            assert {chat["temperature"] for chat in rendered["evaluation"]} == {evaluation}
            # evaluation_sampling's other keys apply to evaluations only, over sampling.
            for key in UNTRUNCATED:
                assert {chat[key] for chat in rendered["training"]} == {sampling[key]}
                assert {chat[key] for chat in rendered["evaluation"]} == {
                    (evaluation_sampling or {}).get(key, sampling[key])
                }
            identity = (await harness.client.get("/health", headers=harness.admin)).json()["identity"]
            assert identity["proxy_configuration"]["temperatures"] == {"training": training, "evaluation": evaluation}

    asyncio.run(run())


def test_a_session_names_its_purpose(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            base = {"attempt_id": "a", "agent": "regression", "task_id": "t"}
            for purpose in ({}, {"purpose": "sdg"}, {"purpose": None}):
                response = await harness.client.post("/admin/sessions", json={**base, **purpose}, headers=harness.admin)
                assert response.status_code == 400 and "purpose must be one of" in response.text, purpose
            session_id, _ = await harness.open("evaluation")
            assert (await harness.summary(session_id))["metadata"]["purpose"] == "evaluation"

    asyncio.run(run())


def _serving(tmp_path: Path, **kwargs: object) -> ServingConfig:
    return ServingConfig(
        model="m",
        revision="r",
        router_url="http://router",
        output_dir=str(tmp_path),
        admin_token_file=str(tmp_path / "admin"),
        worker_urls=("http://engine",),
        **kwargs,
    )


def test_a_service_that_sets_no_sampling_samples_at_the_default_temperature(tmp_path: Path) -> None:
    config = _serving(tmp_path)
    assert (config.training_temperature, config.evaluation_temperature) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("sampling", "evaluation_sampling", "message"),
    [
        pytest.param({"temperature": -0.1}, None, r"proxy.sampling.temperature .* got -0.1", id="negative"),
        pytest.param({"temperature": float("nan")}, None, r"proxy.sampling.temperature .* got nan", id="nan"),
        pytest.param({"temperature": True}, None, r"proxy.sampling.temperature .* got True", id="bool"),
        pytest.param({"temperature": "0.7"}, None, r"proxy.sampling.temperature .* got '0.7'", id="string"),
        pytest.param({"temperature": None}, None, r"proxy.sampling.temperature .* got None", id="null"),
        pytest.param({}, {"temperature": -1}, r"proxy.evaluation_sampling.temperature .* got -1", id="evaluation"),
        pytest.param({}, {"temperature": float("inf")}, r"evaluation_sampling.temperature .* got inf", id="inf"),
        pytest.param({}, {}, "evaluation_sampling must be a non-empty object", id="evaluation-empty"),
        pytest.param({}, ["temperature", 0.7], "evaluation_sampling must be a non-empty object", id="evaluation-list"),
        pytest.param("0.7", None, "serving.sampling must be an object", id="sampling-string"),
    ],
)
def test_an_invalid_temperature_is_refused_when_the_service_starts(
    tmp_path: Path, sampling: object, evaluation_sampling: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _serving(tmp_path, sampling=sampling, evaluation_sampling=evaluation_sampling)


def test_harbor_replay_and_request_precedence(tmp_path: Path) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import AgentProxy

    proxy = object.__new__(AgentProxy)
    bounded = {"temperature": 0.8, "top_k": 20, "top_p": 0.95}
    full = {"temperature": 0.9, "top_k": -1, "top_p": 1.0}
    proxy.config = _serving(tmp_path, weight_updates=True, sampling=bounded, evaluation_sampling=full)
    assert proxy.config.sampling_support_replay and proxy.config.sampler_top_k == 21

    def resolved(purpose: str) -> tuple[float, int, float]:
        chat = {"temperature": 0.3, "top_k": 40, "top_p": 0.7}
        proxy.apply_sampling_and_budget(chat, purpose=purpose, return_sample=False)
        return chat["temperature"], chat["top_k"], chat["top_p"]

    assert resolved("training") == (0.8, 20, 0.95)
    assert resolved("evaluation") == (0.9, -1, 1.0)
    proxy.config = _serving(tmp_path, weight_updates=True, sampling=bounded, evaluation_sampling={"top_p": 1.0})
    assert resolved("evaluation") == (0.8, 40, 1.0)
    proxy.config = _serving(tmp_path, weight_updates=True, sampling=bounded)
    assert resolved("evaluation") == (0.8, 40, 0.7)
    proxy.config = _serving(tmp_path, weight_updates=True, sampling=full, evaluation_sampling=bounded)
    assert not proxy.config.sampling_support_replay and proxy.config.sampler_top_k == 0
    assert resolved("evaluation") == (0.8, 20, 0.95)
    assert not _serving(tmp_path, sampling=bounded).sampling_support_replay
    single = "cosmos_framework.posttrain.roles.rollout.serving.families:SingleTurn"
    assert not _serving(tmp_path, weight_updates=True, model_family=single, sampling=bounded).sampling_support_replay

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Per-token engine weight versions: the patched vLLM stamps each token with the version of the scheduler step that
sampled it; the proxy records them per request as ``weight_version_spans`` (the stateless single-turn client in its
sample) and refuses an engine that omits them or contradicts the admitted version."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm
from cosmos_framework.posttrain.roles.rollout.serving.sessions import EvidenceError, Session
from cosmos_framework.posttrain.roles.rollout.serving.single_turn import _stream_single_turn
from cosmos_framework.posttrain.roles.rollout.serving.types import SINGLE_TURN_ENDPOINT
from cosmos_framework.posttrain.roles.rollout.serving.versions import (
    check_weight_version_spans,
    extend_weight_version_spans,
)
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model
from cosmos_framework.posttrain.tests.helpers.agent_session import record_generation
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes


def _span(start: int, end: int, version: object) -> dict:
    return {"start": start, "end": end, "weight_version": version}


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_spans_extend_a_request_rebased_and_merged_and_are_checked() -> None:
    spans: list[dict] = []
    extend_weight_version_spans(spans, [_span(0, 3, "7")], 3)
    extend_weight_version_spans(spans, [], 0)
    extend_weight_version_spans(spans, [_span(0, 1, "7"), _span(1, 2, "8")], 2)
    assert spans == [_span(0, 4, 7), _span(4, 5, 8)]
    check_weight_version_spans(spans, 5, 7)
    fixed: list[dict] = []
    extend_weight_version_spans(fixed, [_span(0, 2, "default")], 2)
    assert fixed == [_span(0, 2, None)]
    check_weight_version_spans(fixed, 2, None)
    # A refused choice leaves the request's spans as they were.
    with pytest.raises(ValueError, match="carries no weight_version_spans"):
        extend_weight_version_spans(spans, None, 1)
    with pytest.raises(ValueError, match="cover 1 of 2"):
        extend_weight_version_spans(spans, [_span(0, 1, "8")], 2)
    assert spans == [_span(0, 4, 7), _span(4, 5, 8)]
    with pytest.raises(ValueError, match="cover 5 of 6"):
        check_weight_version_spans(spans, 6, 7)
    with pytest.raises(ValueError, match="admitted under 8"):
        check_weight_version_spans(spans, 5, 8)
    with pytest.raises(ValueError, match="admitted under 7"):
        check_weight_version_spans(fixed, 2, 7)


@pytest.mark.L0
@pytest.mark.CPU
def test_a_failed_generation_sampled_before_admission_aborts_the_session() -> None:
    """A failed generation's tokens can still train, so they obey the version rule too."""
    session = Session({"task_id": "failed", "weight_version": 3}, QwenBytes((0,)), "wire-input")
    record_generation(session, error="client disconnected", spans=lambda _, tokens: [_span(0, tokens, 2)])
    record = next(iter(session.requests.values()))
    assert record["status"] == "failed" and session.state == "ABORTED"
    assert "admitted under 3" in record["error"]


async def _record(harness, headers: dict, *, stream: bool = False) -> dict:
    """The proxy's request record of one chat call in a new session; failed calls are recorded too."""
    await harness.client.post("/v1/chat/completions", json=request_body("chat", stream=stream), headers=headers)
    session = next(iter(harness.app.state.proxy.sessions.values()))
    return next(iter(session.requests.values())) | {"session_state": session.state}


@pytest.mark.L1
@pytest.mark.CPU
def test_every_request_records_the_versions_its_tokens_were_sampled_under(
    agent_model: AgentModel, tmp_path: Path
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path / "fixed") as harness:
            _, headers = await harness.open()
            record = await _record(harness, headers, stream=True)
            tokens = len(record["output_token_ids"])
            assert record["status"] == "completed" and record["weight_version_spans"] == [_span(0, tokens, None)]
        async with proxy_harness(agent_model, tmp_path / "training", weight_updates=True) as harness:
            await harness.publish(3)
            _, headers = await harness.open("training")
            harness.token_versions = ["3"] * 2 + ["4"] * (tokens - 2)
            record = await _record(harness, headers, stream=True)
            assert record["weight_version_spans"] == [_span(0, 2, 3), _span(2, tokens, 4)]

    asyncio.run(run())


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.parametrize("versions", [("4", "5"), ("3", "3")], ids=["retracted", "before-admission"])
def test_a_stateless_single_turn_sample_carries_and_checks_its_spans(
    agent_model: AgentModel, tmp_path: Path, versions: tuple[str, str]
) -> None:
    """The stateless relay keeps no session: the trainer-side client records the spans in the sample and refuses
    versions before the one the proxy admitted the call under, as Session.check does."""

    async def run() -> dict:
        async with proxy_harness(
            agent_model, tmp_path, model_family=f"{SingleTurn.__module__}:SingleTurn", weight_updates=True
        ) as harness:
            await harness.publish(4)
            tokens = len(agent_model.tokenizer.encode(harness.text, add_special_tokens=False))
            harness.token_versions = [versions[0]] * 3 + [versions[1]] * (tokens - 3)
            proxy = harness.app.state.proxy
            body = {
                "model": "fixture",
                "prompt_token_ids": agent_model.tokenizer.encode("Question:", add_special_tokens=True),
                "purpose": "training",
                "weight_version": 4,
            }
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=harness.app), base_url="http://proxy"
            ) as http:
                _, sample = await _stream_single_turn(
                    http,
                    SINGLE_TURN_ENDPOINT,
                    body,
                    admin_token=proxy.admin_token,
                    obs_id="q",
                    index=0,
                    prompt_key=None,
                    expected_ids=None,
                    expected_placeholders=None,
                    identity={},
                    collect_routes=False,
                    sampler_top_k=0,
                    check_running=lambda: None,
                )
            return {"sample": sample, "tokens": tokens}

    if versions == ("3", "3"):
        with pytest.raises(EvidenceError, match="admitted under 4"):
            asyncio.run(run())
        return
    result = asyncio.run(run())
    sample, tokens = result["sample"], result["tokens"]
    assert sample["weight_version"] == 4 and sample["weight_update_mode"] == "session_drain"
    assert sample["weight_version_spans"] == [_span(0, 3, 4), _span(3, tokens, 5)]


def _patched_vllm() -> bool:
    try:
        patch_vllm.apply_patch(check=True)
    except (ImportError, RuntimeError):
        return False
    return True


requires_patched_vllm = pytest.mark.skipif(not _patched_vllm(), reason="Requires vllm==0.30.0 with the agent patch")


@pytest.mark.L0
@pytest.mark.CPU
@requires_patched_vllm
def test_the_engine_reports_the_spans_of_exactly_each_outputs_tokens() -> None:
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
    from vllm.v1.engine.output_processor import OutputProcessor

    steps = [([10], "7"), ([11, 12], "7"), ([13], "8"), ([14], "8")]

    def emitted(kind: RequestOutputKind, stream_interval: int) -> list:
        processor = OutputProcessor(None, log_stats=False, stream_interval=stream_interval)
        params = SamplingParams(max_tokens=16, detokenize=False, output_kind=kind)
        processor.add_request(
            EngineCoreRequest("r", [1, 2], None, params, None, time.time(), None, None, None, external_req_id="r"),
            None,
        )
        outputs = []
        for step, (tokens, version) in enumerate(steps):
            finish = FinishReason.LENGTH if step + 1 == len(steps) else None
            core = EngineCoreOutput("r", tokens, finish_reason=finish, weight_version=version)
            outputs += processor.process_outputs([core]).request_outputs
        return outputs

    def spans(outputs: list) -> list:
        return [(len(output.outputs[0].token_ids), output.outputs[0].weight_version_spans) for output in outputs]

    seven, eight = "7", "8"
    assert spans(emitted(RequestOutputKind.DELTA, 1)) == [
        (1, [_span(0, 1, seven)]),
        (2, [_span(0, 2, seven)]),
        (1, [_span(0, 1, eight)]),
        (1, [_span(0, 1, eight)]),
    ]
    # Batched deltas: one output straddles the version change.
    assert spans(emitted(RequestOutputKind.DELTA, 3))[1] == (3, [_span(0, 2, seven), _span(2, 3, eight)])
    assert spans(emitted(RequestOutputKind.FINAL_ONLY, 1)) == [(5, [_span(0, 3, seven), _span(3, 5, eight)])]
    # A consumer that lags merges deltas: the merged spans continue after the tokens it held.
    first, *rest = emitted(RequestOutputKind.DELTA, 1)
    for output in rest:
        first.add(output, aggregate=True)
    assert first.outputs[0].weight_version_spans == [_span(0, 3, seven), _span(3, 5, eight)]

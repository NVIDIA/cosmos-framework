# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Inference timing measures completed engine work without diagnostic profiling."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from starlette.datastructures import Headers

from cosmos_framework.posttrain.roles.rollout import vllm
from cosmos_framework.posttrain.roles.rollout.engine_metrics import EngineMetrics
from cosmos_framework.posttrain.roles.rollout.serving import engine_metrics as serving_metrics
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.utils.profile import ProfileRecord


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("leader", [True, False])
@pytest.mark.parametrize("instrumented", [True, False])
def test_inference_timer_excludes_preparation_and_parsing(
    monkeypatch: pytest.MonkeyPatch, leader: bool, instrumented: bool
) -> None:
    monkeypatch.setenv("POSTTRAIN_PROFILE_LOOP", "0")
    elapsed = 0.0
    recorders: list[EngineMetrics] = []

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    def prepare() -> tuple[Any, list[Any], Any, dict[str, Any]]:
        advance(2.0)
        return None, ["prompt"], None, {}

    def generate(_requests: Any, _params: Any) -> list[Any]:
        assert bool(recorders) == (leader and instrumented)
        advance(7.0)
        return []

    def parse(_state: Any, _outputs: list[Any]) -> list[Trajectory]:
        advance(3.0)
        return []

    def output_identity(_trajectories: list[Trajectory]) -> dict[str, Any]:
        advance(5.0)
        return {}

    log = Mock()
    monkeypatch.setattr(vllm, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(vllm, "_is_replica_leader", lambda: leader)
    monkeypatch.setattr(vllm.logger, "info", log)
    monkeypatch.setattr(ProfileRecord, "_record_memory", Mock(side_effect=AssertionError("memory sampled")))
    body = vllm.VLLMRollout.__new__(vllm.VLLMRollout)
    body.model = SimpleNamespace(
        generate=generate, llm_engine=SimpleNamespace(logger_manager=SimpleNamespace(stat_loggers=recorders))
    )
    body._engine_metrics = EngineMetrics() if leader and instrumented else None
    body._weight_version = 8
    body._execute_training_generation(prepare, parse=parse, output_identity=output_identity, context="timing test")
    assert recorders == []
    metrics = body.take_engine_metrics()
    if leader and instrumented:
        assert [metrics[key] for key in ("prepare_s", "generate_s", "finalize_s")] == [2.0, 7.0, 8.0]
    else:
        assert metrics == {}

    if leader:
        log.assert_called_once_with("timing rollout_generate weight_version=%d inference_s=%.6f requests=%d", 8, 7.0, 1)
    else:
        log.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_report_accumulates_draws_and_drains_once() -> None:
    body = vllm.VLLMRollout.__new__(vllm.VLLMRollout)
    stats = EngineMetrics(generation_s=2.0)
    body._engine_metrics = stats
    scheduler = SimpleNamespace(num_running_reqs=3, num_waiting_reqs=2, num_skipped_waiting_reqs=1, kv_cache_usage=0.5)
    iteration = SimpleNamespace(
        num_prompt_tokens=12,
        num_generation_tokens=8,
        time_to_first_tokens_iter=[0.1, 0.2],
        prompt_token_stats=SimpleNamespace(computed=10),
        num_preempted_reqs=1,
        finished_requests=[
            SimpleNamespace(queued_time=0.2, num_generation_tokens=5),
            SimpleNamespace(queued_time=0.4, num_generation_tokens=3),
        ],
    )
    stats.record(scheduler, iteration)
    scheduler.num_running_reqs = 1
    stats.record(scheduler, None)
    metrics = body.take_engine_metrics()
    assert metrics["output_tokens_per_s"] == 4
    assert metrics["request_queue_mean_s"] == pytest.approx(0.3)
    assert metrics["running_requests_mean"] == 2
    assert metrics["waiting_requests_mean"] == 3
    assert metrics["estimated_computed_tokens_per_iteration"] == 8
    assert metrics["longest_response_tokens"] == 5
    assert metrics["kv_cache_peak_fraction"] == 0.5
    assert metrics["preemptions"] == 1
    assert not any(key.startswith("spec_decode_") for key in metrics)
    assert body.take_engine_metrics() == {}


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_report_derives_speculative_decoding_acceptance_per_batch() -> None:
    body = vllm.VLLMRollout.__new__(vllm.VLLMRollout)
    body._engine_metrics = EngineMetrics(generation_s=1.0)

    def scheduler(drafts: int, drafted: list[int], accepted: list[int]) -> SimpleNamespace:
        spec = SimpleNamespace(
            num_drafts=drafts,
            num_draft_tokens=sum(drafted),
            num_accepted_tokens=sum(accepted),
            num_draft_tokens_per_pos=drafted,
            num_accepted_tokens_per_pos=accepted,
        )
        return SimpleNamespace(
            num_running_reqs=4,
            num_waiting_reqs=0,
            num_skipped_waiting_reqs=0,
            kv_cache_usage=0.1,
            spec_decoding_stats=spec,
        )

    # Four drafts of three tokens, then two drafts that adaptive verification cut to one token.
    body._engine_metrics.record(scheduler(4, [4, 4, 4], [3, 2, 1]), None)
    body._engine_metrics.record(scheduler(2, [2, 0, 0], [1, 0, 0]), None)
    body._engine_metrics.record(SimpleNamespace(**{**vars(scheduler(0, [], [])), "spec_decoding_stats": None}), None)
    metrics = body.take_engine_metrics()

    assert metrics["spec_decode_tokens_per_forward"] == pytest.approx(1 + 7 / 6)
    assert metrics["spec_decode_draft_tokens_per_forward"] == pytest.approx(14 / 6)
    assert metrics["spec_decode_acceptance_rate"] == pytest.approx(7 / 14)
    assert metrics["spec_decode_acceptance_rate_pos_0"] == pytest.approx(4 / 6)
    assert metrics["spec_decode_acceptance_rate_pos_1"] == pytest.approx(2 / 4)
    assert metrics["spec_decode_acceptance_rate_pos_2"] == pytest.approx(1 / 4)
    assert "spec_decode_tokens_per_forward" not in body.take_engine_metrics()


@pytest.mark.L0
@pytest.mark.CPU
def test_one_token_completion_only_computes_prompt_positions() -> None:
    stats = EngineMetrics(generation_s=1.0)
    scheduler = SimpleNamespace(num_running_reqs=1, num_waiting_reqs=0, num_skipped_waiting_reqs=0, kv_cache_usage=0.1)
    iteration = SimpleNamespace(
        num_prompt_tokens=10,
        prompt_token_stats=SimpleNamespace(computed=10),
        num_generation_tokens=1,
        time_to_first_tokens_iter=[0.1],
        num_preempted_reqs=0,
        finished_requests=[],
    )
    stats.record(scheduler, iteration)
    assert stats.metrics()["estimated_computed_tokens_per_iteration"] == 10
    assert stats.metrics()["output_tokens"] == 1


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "llm_engine",
    [None, SimpleNamespace(), SimpleNamespace(logger_manager=SimpleNamespace())],
    ids=["no_engine", "no_logger_manager", "no_stat_loggers"],
)
def test_missing_stat_loggers_disable_engine_metrics_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, llm_engine: Any
) -> None:
    monkeypatch.setenv("POSTTRAIN_PROFILE_LOOP", "0")
    calls: list[Any] = []

    def generate(requests: Any, _params: Any) -> list[Any]:
        calls.append(requests)
        return []

    warning = Mock()
    monkeypatch.setattr(vllm, "_is_replica_leader", lambda: True)
    monkeypatch.setattr(vllm.logger, "warning", warning)
    monkeypatch.setattr(ProfileRecord, "_record_memory", Mock(side_effect=AssertionError("memory sampled")))
    body = vllm.VLLMRollout.__new__(vllm.VLLMRollout)
    body.model = SimpleNamespace(generate=generate, llm_engine=llm_engine)
    body._engine_metrics = EngineMetrics()
    body._weight_version = 0
    for _ in range(2):
        body._execute_training_generation(
            lambda: (None, ["prompt"], None, {}),
            parse=lambda _state, _outputs: [],
            output_identity=lambda _trajectories: {},
            context="missing stat loggers",
        )
    assert calls == [["prompt"], ["prompt"]]
    warning.assert_called_once()
    assert "stat_loggers" in warning.call_args.args[0]
    assert body.take_engine_metrics() == {}


@pytest.mark.L0
@pytest.mark.CPU
def test_served_scrape_rotates_on_a_paused_engine_while_a_request_stays_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """A retract publication keeps training calls open: a running engine refuses the scrape, a paused one rotates."""
    monkeypatch.setenv("VLLM_API_KEY", "key")
    clock = [0.0]
    monkeypatch.setattr(serving_metrics, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    paused = [False]

    async def is_paused() -> bool:
        return paused[0]

    loggers: list[EngineMetrics] = []
    engine = SimpleNamespace(logger_manager=SimpleNamespace(stat_loggers=loggers), is_paused=is_paused)
    app_ref = SimpleNamespace(state=SimpleNamespace(engine_client=engine))
    streamed, release = asyncio.Event(), asyncio.Event()

    def generated(tokens: int) -> SimpleNamespace:
        return SimpleNamespace(
            num_prompt_tokens=0,
            num_generation_tokens=tokens,
            time_to_first_tokens_iter=[],
            prompt_token_stats=SimpleNamespace(computed=0),
            num_preempted_reqs=0,
            finished_requests=[],
        )

    async def generate(_scope: Any, _receive: Any, send: Any) -> None:
        clock[0] = 1.0
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        loggers[0].record(None, generated(5))
        clock[0] = 2.0
        await send({"type": "http.response.body", "body": b"a", "more_body": True})
        streamed.set()
        await release.wait()
        clock[0] = 8.0
        await send({"type": "http.response.body", "body": b"b", "more_body": True})
        clock[0] = 9.0
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    middleware = serving_metrics.ServingMetricsMiddleware(generate)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def ignore(_message: Any) -> None:
        return None

    async def call(path: str, headers: list[tuple[bytes, bytes]], send: Any = ignore) -> None:
        scope = {"type": "http", "method": "POST", "path": path, "headers": headers, "app": app_ref}
        await middleware(scope, receive, send)

    async def scrape(at: float) -> tuple[int, dict[str, Any]]:
        clock[0] = at
        sent: list[dict[str, Any]] = []

        async def collect(message: dict[str, Any]) -> None:
            sent.append(message)

        await call(serving_metrics.METRICS_ROUTE, [(b"authorization", b"Bearer key")], collect)
        return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent[1:]))

    async def scenario() -> list[tuple[int, dict[str, Any]]]:
        request = asyncio.ensure_future(call("/inference/v1/generate", [(b"x-posttrain-training", b"1")]))
        await streamed.wait()
        answers = [await scrape(5.0)]
        paused[0] = True
        answers.append(await scrape(6.0))
        # Tokens recorded after the rotation belong to the next batch only.
        loggers[0].record(None, generated(3))
        release.set()
        await request
        paused[0] = False
        answers.append(await scrape(10.0))
        return answers

    (refused, _), (status, first), (last_status, second) = asyncio.run(scenario())
    phases = ("prepare_s", "generate_s", "finalize_s", "output_tokens")
    assert refused == 409
    assert status == 200 and [first[key] for key in phases] == [1.0, 1.0, 0.0, 5]
    assert last_status == 200 and [second[key] for key in phases] == [0.0, 6.0, 1.0, 3]
    assert loggers == []

    # Paused scrapes split calls without changing the engine's phase or token totals: time whose phase is not known
    # yet (before the headers, after the last output) is reported by a later scrape, and time a sibling already
    # reported counts once. Each call is a list of events (time, content type or body or None to close). Cases: a
    # stream scraped before its headers and after its last output, the same before its headers only, a final-only
    # call, and two streams whose spans overlap a scrape.
    stream = (b"content-type", b"text/event-stream")
    final_only = (b"content-type", b"application/json")
    cases = (
        ([[(4.0, stream), (6.0, b"x"), (10.0, None)]], [3.0, 8.0], (4.0, 2.0, 4.0, 4)),
        ([[(8.0, stream), (9.0, b"x"), (9.0, None)]], [6.0], (8.0, 1.0, 0.0, 4)),
        ([[(8.0, final_only), (9.0, b"x"), (9.0, None)]], [6.0], (0.0, 9.0, 0.0, 4)),
        (
            [[(1.0, stream), (2.0, b"x"), (7.0, b"x"), (8.0, None)], [(1.0, stream), (4.0, b"x"), (4.0, None)]],
            [5.0],
            (1.0, 6.0, 1.0, 4),
        ),
    )

    async def respond(scope: Any, _receive: Any, send: Any) -> None:
        go, done, events = calls[int(Headers(scope=scope)["x-call"])]
        for at, event in events:
            await go.get()
            clock[0] = at
            if isinstance(event, tuple):
                await send({"type": "http.response.start", "status": 200, "headers": [event]})
            elif event is not None:
                await send({"type": "http.response.body", "body": event, "more_body": True})
            done.put_nowait(None)

    async def run(case_calls: list[Any], pauses: list[float]) -> tuple[float, ...]:
        calls[:] = [(asyncio.Queue(), asyncio.Queue(), events) for events in case_calls]
        clock[0] = 0.0
        requests = [
            asyncio.ensure_future(
                call("/inference/v1/generate", [(b"x-posttrain-training", b"1"), (b"x-call", str(i).encode())])
            )
            for i in range(len(calls))
        ]
        await asyncio.sleep(0)  # the calls arrive at 0 s
        # Tokens generated before the first scrape count in its step, even when it has no phase time to report yet.
        loggers[0].record(None, generated(4))
        steps = sorted(
            [(at, 0, -1) for at in pauses] + [(at, 1, i) for i, (_, _, ev) in enumerate(calls) for at, _ in ev]
        )
        reports = []
        for at, is_event, i in steps:
            if is_event:
                calls[i][0].put_nowait(None)
                await calls[i][1].get()
            else:
                paused[0] = True
                reports.append((await scrape(at))[1])
                paused[0] = False
        await asyncio.gather(*requests)
        reports.append((await scrape(20.0))[1])
        totals = tuple(sum(report.get(key, 0) for report in reports) for key in phases)
        return totals, reports[0]["output_tokens"]

    calls: list[Any] = []
    for case_calls, pauses, unsplit in cases:
        totals = []
        for split in (pauses, []):
            middleware = serving_metrics.ServingMetricsMiddleware(respond)
            totals.append(asyncio.run(run(case_calls, split)))
        assert totals == [(unsplit, 4), (unsplit, 4)]

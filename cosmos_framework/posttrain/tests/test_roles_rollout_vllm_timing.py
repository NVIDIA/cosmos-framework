# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Inference timing measures completed engine work without diagnostic profiling."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from cosmos_framework.posttrain.roles.rollout import vllm
from cosmos_framework.posttrain.roles.rollout.engine_metrics import EngineMetrics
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

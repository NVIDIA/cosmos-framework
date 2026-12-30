# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU laws for opt-in request admission, deadlines, cleanup, and configuration."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from cosmos_framework.posttrain.config.rl import (
    ImageRewardConfig,
    ImageRewardGatewayConfig,
    RewardRequestSchedulingConfig,
    VideoRewardConfig,
)
from cosmos_framework.posttrain.roles.reward import scheduling
from cosmos_framework.posttrain.roles.reward.scheduling import (
    RequestDeadline,
    RequestDeadlineExceeded,
    RequestScheduler,
)


class _Clock:
    value: float = 0.0

    def __call__(self) -> float:
        return self.value


@pytest.mark.L0
@pytest.mark.CPU
def test_serial_request_scheduler_never_constructs_executor_and_stays_on_caller_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller = threading.get_ident()
    phases: list[tuple[str, int]] = []

    def unexpected_executor(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("serial request scheduling must not construct an executor")

    def prepare(item: int, _deadline: RequestDeadline) -> int:
        assert threading.get_ident() == caller
        phases.append(("prepare", item))
        return item * 2

    def evaluate(prepared: int, _deadline: RequestDeadline) -> int:
        assert threading.get_ident() == caller
        phases.append(("evaluate", prepared))
        return prepared + 1

    monkeypatch.setattr(scheduling, "ThreadPoolExecutor", unexpected_executor)
    results = RequestScheduler(1, 5).run((1, 2), prepare=prepare, evaluate=evaluate)

    assert results == (3, 5)
    assert phases == [("prepare", 1), ("evaluate", 2), ("prepare", 2), ("evaluate", 4)]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("concurrency", [1, 2])
def test_empty_request_scheduler_invokes_neither_callback(concurrency: int) -> None:
    def unexpected_callback(_item: int, _deadline: RequestDeadline) -> int:
        raise AssertionError("empty input must not call a provider")

    assert RequestScheduler(concurrency, 5).run((), prepare=unexpected_callback, evaluate=unexpected_callback) == ()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("concurrency", [1, 2])
def test_request_deadline_includes_preparation_without_resetting_at_evaluation(concurrency: int) -> None:
    clock = _Clock()
    observed: list[RequestDeadline] = []

    def prepare(item: int, deadline: RequestDeadline) -> int:
        observed.append(deadline)
        clock.value += 2
        return item

    def evaluate(item: int, deadline: RequestDeadline) -> int:
        assert deadline == observed[0] == RequestDeadline(0, 5)
        assert deadline.expires_monotonic - clock() == 3
        clock.value += 1
        return item

    assert RequestScheduler(concurrency, 5, clock=clock).run((7,), prepare=prepare, evaluate=evaluate) == (7,)
    assert clock.value == 3


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("late_phase", ["prepare", "evaluate"])
def test_expired_preparation_is_not_evaluated_and_expired_callback_result_is_not_accepted(
    concurrency: int, late_phase: str
) -> None:
    clock = _Clock()
    evaluated: list[int] = []

    def prepare(item: int, deadline: RequestDeadline) -> int:
        if late_phase == "prepare":
            clock.value = deadline.expires_monotonic
        return item

    def evaluate(item: int, deadline: RequestDeadline) -> int:
        evaluated.append(item)
        clock.value = deadline.expires_monotonic
        return item

    with pytest.raises(RequestDeadlineExceeded, match="absolute deadline"):
        RequestScheduler(concurrency, 5, clock=clock).run((7,), prepare=prepare, evaluate=evaluate)

    assert evaluated == ([] if late_phase == "prepare" else [7])


@pytest.mark.L0
@pytest.mark.CPU
def test_waiting_for_a_request_slot_does_not_consume_the_next_request_deadline() -> None:
    clock = _Clock()
    first_started = threading.Event()
    release_first = threading.Event()
    deadlines: dict[int, RequestDeadline] = {}

    def prepare(item: int, deadline: RequestDeadline) -> int:
        deadlines[item] = deadline
        return item

    def evaluate(item: int, deadline: RequestDeadline) -> int:
        if item == 0:
            first_started.set()
            assert release_first.wait(timeout=5)
        elif item == 1:
            try:
                assert first_started.wait(timeout=5)
                clock.value = 4
            finally:
                release_first.set()
        else:
            assert deadline == RequestDeadline(4, 9)
        return item

    try:
        results = RequestScheduler(2, 5, clock=clock).run((0, 1, 2), prepare=prepare, evaluate=evaluate)
    finally:
        release_first.set()

    assert results == (0, 1, 2)
    assert deadlines == {0: RequestDeadline(0, 5), 1: RequestDeadline(0, 5), 2: RequestDeadline(4, 9)}


class _PreparationAborted(BaseException):
    """Exercise cleanup outside the ordinary Exception hierarchy."""


@pytest.mark.L0
@pytest.mark.CPU
def test_preparation_base_exception_settles_admitted_work_and_stops_new_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = threading.Event()
    release = threading.Event()
    settled = threading.Event()
    prepared: list[int] = []
    evaluated: list[int] = []
    aborted = _PreparationAborted("preparation interrupted")
    shutdown = ThreadPoolExecutor.shutdown

    def observed_shutdown(executor: ThreadPoolExecutor, wait: bool = True, *, cancel_futures: bool = False) -> None:
        # Release the real executor's admitted call only once its cleanup starts.
        # Returning from run before this callback settles would violate the worker barrier.
        assert wait
        release.set()
        shutdown(executor, wait=wait, cancel_futures=cancel_futures)

    def prepare(item: int, _deadline: RequestDeadline) -> int:
        prepared.append(item)
        if item == 1:
            assert active.wait(timeout=5)
            raise aborted
        return item

    def evaluate(item: int, _deadline: RequestDeadline) -> int:
        evaluated.append(item)
        active.set()
        try:
            assert release.wait(timeout=5)
            return item
        finally:
            settled.set()

    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", observed_shutdown)
    try:
        with pytest.raises(_PreparationAborted) as raised:
            RequestScheduler(2, 10).run((0, 1, 2), prepare=prepare, evaluate=evaluate)
    finally:
        release.set()

    assert raised.value is aborted
    assert settled.is_set()
    assert prepared == [0, 1]
    assert evaluated == [0]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.5])
def test_request_scheduler_rejects_invalid_concurrency(limit: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        RequestScheduler(cast(int, limit), 5)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("deadline", [True, 0, -1, float("nan"), float("inf"), "5"])
def test_request_scheduler_rejects_invalid_deadline(deadline: object) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        RequestScheduler(1, cast(float, deadline))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("limit", [True, False, 0, -1, 33, 1.5])
def test_request_scheduling_config_rejects_invalid_limits(limit: object) -> None:
    with pytest.raises(ValueError, match=r"integer in \[1,32\]"):
        RewardRequestSchedulingConfig(max_concurrency=cast(int, limit))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("config_type", [VideoRewardConfig, ImageRewardConfig])
def test_media_request_scheduling_reconstructs_a_nested_mapping(config_type: type[VideoRewardConfig]) -> None:
    config = config_type(
        provider_revision="scheduler-test-v1",
        request_scheduling=cast(RewardRequestSchedulingConfig, {"max_concurrency": 2}),
    )

    assert isinstance(config.request_scheduling, RewardRequestSchedulingConfig)
    assert config.request_scheduling.max_concurrency == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_concrete_request_scheduling_default_supports_nested_hydra_override() -> None:
    schema = OmegaConf.structured(VideoRewardConfig(provider_revision="scheduler-test-v1"))
    assert schema.request_scheduling.max_concurrency == 1
    merged = OmegaConf.merge(schema, OmegaConf.from_dotlist(["request_scheduling.max_concurrency=2"]))
    reconstructed = OmegaConf.to_object(merged)

    assert isinstance(reconstructed, VideoRewardConfig)
    assert isinstance(reconstructed.request_scheduling, RewardRequestSchedulingConfig)
    assert reconstructed.request_scheduling.max_concurrency == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_removed_image_gateway_concurrency_is_rejected_in_mapping_and_hydra() -> None:
    with pytest.raises(TypeError, match="max_concurrency"):
        ImageRewardConfig(
            provider_revision="scheduler-test-v1",
            image_gateway=cast(ImageRewardGatewayConfig, {"model": "PickScore", "max_concurrency": 2}),
        )
    schema = OmegaConf.structured(ImageRewardConfig(provider_revision="scheduler-test-v1"))
    with pytest.raises(ConfigKeyError, match="max_concurrency"):
        OmegaConf.merge(schema, OmegaConf.from_dotlist(["image_gateway.max_concurrency=2"]))

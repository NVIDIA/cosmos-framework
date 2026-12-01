# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sleep/wake transitions of offloadable runtime components."""

import threading
import time
from concurrent.futures import Future

import pytest

pytest.importorskip("torch")
pytest.importorskip("pytriton")
from cosmos3_serving.generator.runtime.component import (  # noqa: E402
    Offloadable,
    OffloadingError,
)


class _FakeComponent(Offloadable):
    def __init__(self, sleep_delay: float = 0.0):
        super().__init__()
        self.sleep_call_count = 0
        self.wake_up_call_count = 0
        self._sleep_delay = sleep_delay

    def _sleep(self):
        time.sleep(self._sleep_delay)
        self.sleep_call_count += 1

    def _wake_up(self):
        time.sleep(self._sleep_delay)
        self.wake_up_call_count += 1


def test_sleep_sets_is_asleep():
    c = _FakeComponent()
    assert not c._is_asleep
    c.sleep()
    assert c._is_asleep
    assert c.sleep_call_count == 1


def test_wake_up_clears_is_asleep():
    c = _FakeComponent()
    c.sleep()
    c.wake_up()
    assert not c._is_asleep
    assert c.wake_up_call_count == 1


def test_double_sleep_raises():
    c = _FakeComponent()
    c.sleep()
    with pytest.raises(OffloadingError, match="already asleep"):
        c.sleep()


def test_wake_up_when_awake_raises():
    with pytest.raises(OffloadingError, match="already awake"):
        _FakeComponent().wake_up()


def test_sleep_wake_cycle_repeatable():
    c = _FakeComponent()
    for _ in range(3):
        c.sleep()
        c.wake_up()
    assert c.sleep_call_count == 3
    assert c.wake_up_call_count == 3


def test_start_sleep_returns_future():
    c = _FakeComponent()
    f = c.start_sleep()
    assert isinstance(f, Future)
    f.result()
    assert c._is_asleep


def test_start_wake_up_returns_future():
    c = _FakeComponent()
    c.sleep()
    f = c.start_wake_up()
    assert isinstance(f, Future)
    f.result()
    assert not c._is_asleep


def test_start_sleep_when_already_asleep_raises():
    c = _FakeComponent()
    c.sleep()
    with pytest.raises(OffloadingError, match="already asleep"):
        c.start_sleep()


def test_start_wake_up_when_already_awake_raises():
    with pytest.raises(OffloadingError, match="already awake"):
        _FakeComponent().start_wake_up()


def test_start_sleep_while_in_progress_raises():
    c = _FakeComponent(sleep_delay=0.1)
    c.start_sleep()
    with pytest.raises(OffloadingError, match="already in progress"):
        c.start_sleep()


def test_start_wake_while_in_progress_raises():
    c = _FakeComponent(sleep_delay=0.1)
    c.sleep()
    c.start_wake_up()
    with pytest.raises(OffloadingError, match="already in progress"):
        c.start_wake_up()


def test_await_sleep_blocks_until_done():
    c = _FakeComponent(sleep_delay=0.05)
    c.start_sleep()
    c.await_sleep()
    assert c._is_asleep


def test_await_wake_up_blocks_until_done():
    c = _FakeComponent(sleep_delay=0.05)
    c.sleep()
    c.start_wake_up()
    c.await_wake_up()
    assert not c._is_asleep


def test_await_sleep_when_already_asleep_is_noop():
    c = _FakeComponent()
    c.sleep()
    c.await_sleep()
    assert c._is_asleep


def test_await_wake_up_when_already_awake_is_noop():
    c = _FakeComponent()
    c.await_wake_up()
    assert not c._is_asleep


def test_await_sleep_without_start_raises():
    with pytest.raises(OffloadingError, match="Cannot await sleep before starting it"):
        _FakeComponent().await_sleep()


def test_await_wake_up_without_start_raises():
    c = _FakeComponent()
    c.sleep()
    with pytest.raises(OffloadingError, match="Cannot await wake up before starting it"):
        c.await_wake_up()


def test_full_async_cycle():
    c = _FakeComponent(sleep_delay=0.02)
    c.start_sleep()
    c.await_sleep()
    assert c._is_asleep
    c.start_wake_up()
    c.await_wake_up()
    assert not c._is_asleep


def test_ensure_awake_on_awake_component_does_nothing():
    c = _FakeComponent()
    c.ensure_awake()
    assert not c._is_asleep
    assert c.wake_up_call_count == 0


def test_ensure_awake_wakes_a_sleeping_component_once():
    c = _FakeComponent()
    c.sleep()
    c.ensure_awake()
    assert not c._is_asleep
    assert c.wake_up_call_count == 1


def test_ensure_awake_awaits_a_pending_wake_up():
    c = _FakeComponent(sleep_delay=0.05)
    c.sleep()
    c.start_wake_up()
    c.ensure_awake()
    assert not c._is_asleep
    assert c.wake_up_call_count == 1


def test_concurrent_start_sleep_only_one_succeeds():
    c = _FakeComponent(sleep_delay=0.05)
    successes = []
    errors = []

    def try_sleep():
        try:
            c.start_sleep()
            successes.append(1)
        except OffloadingError:
            errors.append(1)

    threads = [threading.Thread(target=try_sleep) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(successes) == 1
    assert len(errors) == 4


def test_await_sleep_from_different_thread():
    c = _FakeComponent(sleep_delay=0.1)
    c.start_sleep()
    result = {}

    def await_in_thread():
        c.await_sleep()
        result["asleep"] = c._is_asleep

    t = threading.Thread(target=await_in_thread)
    t.start()
    t.join(timeout=3.0)
    assert result.get("asleep") is True


def test_sleep_future_cleared_after_await():
    c = _FakeComponent()
    c.start_sleep()
    c.await_sleep()
    assert c._sleep_future is None


def test_wake_future_cleared_after_await():
    c = _FakeComponent()
    c.sleep()
    c.start_wake_up()
    c.await_wake_up()
    assert c._wake_up_future is None

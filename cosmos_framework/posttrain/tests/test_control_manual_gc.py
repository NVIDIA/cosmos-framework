# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise cyclic reclamation and process-local GC ownership at batch boundaries."""

from __future__ import annotations

import gc
import os
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock

import pytest

from cosmos_framework.posttrain.callbacks.manual_gc import ManualGC
from cosmos_framework.posttrain.config.rl import GRPOConfig, OPDConfig
from cosmos_framework.posttrain.control.lifecycle import (
    ControllerLifecycleObservers,
    WorkerGroupGate,
    build_worker_gates,
)
from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
from cosmos_framework.posttrain.workers.worker_group import Handle, WorkerGroup


@contextmanager
def _manual_gc(policy: WorkerGroup, every: int, warm_up: int, generation: int) -> Iterator[Callable[[int], float]]:
    lifecycle = ControllerLifecycleObservers()
    with lifecycle.worker_gate(ManualGC(policy, every, warm_up, generation)):
        yield lambda step: lifecycle.on_cycle_end(step)["timer/manual_gc_s"]
    assert lifecycle.on_cycle_end(0) == {}


class _Cycle:
    def __init__(self) -> None:
        self.cycle: _Cycle = self


def _unreachable_cycle() -> weakref.ReferenceType[_Cycle]:
    value = _Cycle()
    return weakref.ref(value)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("initially_enabled", [False, True])
def test_manual_gc_leaves_shared_local_process_unchanged(initially_enabled: bool) -> None:
    original = gc.isenabled()
    policy = WorkerGroup("policy", "trainer")
    try:
        (gc.enable if initially_enabled else gc.disable)()
        for every in (0, 5):
            with _manual_gc(policy, every=every, warm_up=3, generation=1) as collect:
                for step in range(1, 9):
                    assert collect(step) == 0.0
                    assert gc.isenabled() == initially_enabled
        assert gc.isenabled() == initially_enabled
    finally:
        (gc.enable if original else gc.disable)()


def _actor_cycle(host: Any, create: bool = False) -> tuple[bool, bool]:
    if create:
        host.cycle_ref = _unreachable_cycle()
    return gc.isenabled(), host.cycle_ref() is not None


class _GCState:
    def state(self) -> tuple[int, bool]:
        return os.getpid(), gc.isenabled()


@pytest.mark.L1
@pytest.mark.CPU
def test_bound_gc_capability_requires_exclusive_worker_process() -> None:
    ray = pytest.importorskip("ray")
    policy = WorkerGroup("policy", "trainer")
    teacher = WorkerGroup("teacher", "teacher")
    isolated = WorkerGroup("isolated", "trainer")
    config = GRPOConfig(manual_gc_warm_up=0)
    lifecycle = ControllerLifecycleObservers()
    with TemporaryDirectory(prefix="ptgc-") as ray_dir:
        try:
            bind_device_groups(
                [
                    DeviceGroup(
                        (
                            ActorGroup((policy, teacher), lambda: {"policy": _GCState(), "teacher": _GCState()}),
                            ActorGroup((isolated,), lambda: {"isolated": _GCState()}),
                        ),
                        device="cpu",
                    )
                ],
                backend="ray",
                temp_dir=ray_dir,
            )
            before = policy.state().result()
            isolated_before = isolated.state().result()
            assert teacher.state().result() == before
            assert isolated_before[0] != before[0]
            assert not policy.supports_manual_gc and not teacher.supports_manual_gc
            assert isolated.supports_manual_gc
            with lifecycle.worker_gates(build_worker_gates(config, {"policy": policy})):
                for step in range(1, 7):
                    assert lifecycle.on_cycle_end(step) == {"timer/manual_gc_s": 0.0}
                assert policy.state().result() == teacher.state().result() == before
            with lifecycle.worker_gates(build_worker_gates(config, {"policy": isolated})):
                assert isolated.state().result() == (isolated_before[0], False)
                assert policy.state().result() == teacher.state().result() == before
            assert isolated.state().result() == isolated_before
        finally:
            ray.shutdown()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("primary_at", [None, "start", "training", "interrupt"])
def test_manual_gc_restoration_failure_preserves_only_an_existing_error(primary_at: str | None) -> None:
    restoration_error = ValueError("restoration failed")
    primary_error = KeyboardInterrupt() if primary_at == "interrupt" else RuntimeError("primary failed")
    result = Mock(side_effect=[primary_error if primary_at == "start" else None, restoration_error])
    policy = Mock(spec=WorkerGroup, supports_manual_gc=True)
    policy.name = "policy"
    policy.set_manual_gc.return_value = Handle(ref="gc-rpc", getter=result)
    lifecycle = ControllerLifecycleObservers()
    expected = restoration_error if primary_at is None else primary_error
    with pytest.raises(type(expected)) as raised:
        with lifecycle.worker_gate(ManualGC(policy, every=5, warm_up=0, generation=1)):
            if primary_at is not None:
                raise primary_error
    assert raised.value is expected
    assert result.call_count == 2  # Activation and restoration were both awaited.
    assert lifecycle.on_cycle_end(1) == {}


@pytest.mark.L1
@pytest.mark.CPU
def test_manual_gc_warmup_and_policy_only_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    ray = pytest.importorskip("ray")
    from cosmos_framework.posttrain.workers.grid import GridBackend
    from cosmos_framework.posttrain.workers.ray import _Host

    # The expected "training failed" below must not reach Sentry; set before ray.init so the workers inherit it.
    monkeypatch.setenv("SENTRY_DSN", "")
    # Ray's session suffix must fit in the Unix socket path limit.
    ray_dir = TemporaryDirectory(prefix="ptgc-")
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False, _temp_dir=ray_dir.name)
    original = gc.isenabled()
    try:
        policy_actor, rollout_actor = _Host.remote(), _Host.remote()
        actors = (policy_actor, rollout_actor)
        policy = WorkerGroup("policy", "trainer")
        policy._bind_backend(
            GridBackend(
                {(0, 0): ("policy", policy_actor), (0, 1): ("rollout", rollout_actor)},
                (1, 2),
                wg_shapes={"policy": (1, 1)},
                peers={"policy": policy_actor, "rollout": rollout_actor},
                process_isolated=True,
            )
        )
        before = ray.get([actor.run.remote(_actor_cycle, None, True) for actor in actors])
        before_enabled = [enabled for enabled, _ in before]
        defaults = GRPOConfig()
        with _manual_gc(
            policy, defaults.manual_gc_every, defaults.manual_gc_warm_up, defaults.manual_gc_generation
        ) as collect:
            # Ordinary GRPO runs use ten warm-up cycles, then collect every five cycles.
            for step in range(1, 10):
                assert collect(step) == 0.0
                states = ray.get([actor.run.remote(_actor_cycle) for actor in actors])
                assert [enabled for enabled, _ in states] == before_enabled
            collect(10)
            assert ray.get(policy_actor.run.remote(_actor_cycle, None, True)) == (False, True)
            for step in range(11, 15):
                assert collect(step) == 0.0
            assert ray.get(policy_actor.run.remote(_actor_cycle)) == (False, True)
            collect(15)
            states = ray.get([actor.run.remote(_actor_cycle) for actor in actors])
            assert states[0] == (False, False)
            assert states[1][0] == before_enabled[1]
            assert gc.isenabled() == original
        assert ray.get(policy_actor.run.remote(_actor_cycle))[0] == before_enabled[0]
        with pytest.raises(RuntimeError, match="training failed"):
            with _manual_gc(policy, every=5, warm_up=3, generation=1) as collect:
                # Resuming at model step 100 still warms up three cycles in these new processes.
                for step in (101, 102):
                    assert collect(step) == 0.0
                    states = ray.get([actor.run.remote(_actor_cycle) for actor in actors])
                    assert [enabled for enabled, _ in states] == before_enabled
                collect(103)
                assert ray.get(policy_actor.run.remote(_actor_cycle, None, True)) == (False, True)
                for step in (104, 105, 106, 107):
                    assert collect(step) == 0.0
                assert ray.get(policy_actor.run.remote(_actor_cycle)) == (False, True)
                collect(108)
                assert ray.get(policy_actor.run.remote(_actor_cycle)) == (False, False)
                assert ray.get(rollout_actor.run.remote(_actor_cycle))[0] == before_enabled[1]
                assert gc.isenabled() == original
                raise RuntimeError("training failed")
        after = ray.get([actor.run.remote(_actor_cycle) for actor in actors])
        assert [enabled for enabled, _ in after] == before_enabled
        opd_defaults = OPDConfig()
        with _manual_gc(
            policy,
            every=opd_defaults.manual_gc_every,
            warm_up=opd_defaults.manual_gc_warm_up,
            generation=opd_defaults.manual_gc_generation,
        ) as collect:
            for step in range(1, 21):
                assert collect(step) == 0.0
                assert ray.get(policy_actor.run.remote(_actor_cycle))[0] == before_enabled[0]
        with _manual_gc(policy, every=5, warm_up=0, generation=1):
            assert ray.get(policy_actor.run.remote(_actor_cycle))[0] is False
        assert ray.get(policy_actor.run.remote(_actor_cycle))[0] == before_enabled[0]
        assert gc.isenabled() == original
    finally:
        ray.shutdown()
        ray_dir.cleanup()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("fail_at", ["start", "cycle"])
def test_worker_gate_propagates_failure_and_cleans_up(fail_at: str) -> None:
    events: list[str] = []

    class FailingGate(WorkerGroupGate):
        def on_start(self) -> None:
            events.append("start")
            if fail_at == "start":
                raise RuntimeError("gate failed")

        def on_cycle_end(self, step: int) -> dict[str, float]:
            events.append("cycle")
            raise RuntimeError("gate failed")

        def on_end(self) -> None:
            events.append("end")

    lifecycle = ControllerLifecycleObservers()
    with pytest.raises(RuntimeError, match="gate failed"):
        with lifecycle.worker_gate(FailingGate(WorkerGroup("policy", "trainer"))):
            lifecycle.on_cycle_end(1)
    assert events == (["start", "end"] if fail_at == "start" else ["start", "cycle", "end"])
    assert lifecycle.on_cycle_end(2) == {}

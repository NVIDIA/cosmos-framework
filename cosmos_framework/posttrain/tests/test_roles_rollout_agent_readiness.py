# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Readiness ownership across real Role process lifecycles with a model-free supervisor."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from cosmos_framework.posttrain.config.build import REPLICA_INDEX_ENV
from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole
from cosmos_framework.posttrain.tests.helpers.agent_service import owned_role, publish_record, service_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_unstarted_role_rejects_a_stale_connection(tmp_path: Path) -> None:
    role = AgentRolloutRole(str(service_config(tmp_path)))
    ready = role.output / "service-ready.json"
    ready.write_text(
        json.dumps(
            {
                "proxy_url": "http://unused.invalid",
                "admin_token_file": "unused",
                "model": "fixture-model",
                "ready_file": str(ready),
            }
        )
    )
    try:
        assert not role.is_ready()
        with pytest.raises(RuntimeError, match="not ready"):
            role.serving_connection()
    finally:
        role.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_live_launch_rejects_another_launch_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    with owned_role(tmp_path, monkeypatch, publish=False) as (role, current):
        assert not role.is_ready()
        stale = current["connection"] if legacy else {**current, "launch_id": uuid4().hex}
        publish_record(role, stale)
        assert not role.is_ready()
        publish_record(role, current)
        assert role.is_ready()
        assert role.serving_connection().proxy_url == current["connection"]["proxy_url"]


def test_close_recreate_rejects_late_previous_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with owned_role(tmp_path, monkeypatch) as (previous, old_record):
        assert previous.is_ready()
    assert not previous.is_ready()
    assert (tmp_path / "serving/service-ready.json").exists()
    with owned_role(tmp_path, monkeypatch, publish=False) as (current, new_record):
        assert old_record["launch_id"] != new_record["launch_id"]
        assert not (current.output / "service-ready.json").exists()
        assert not current.is_ready()
        publish_record(current, old_record)
        assert not current.is_ready()
        publish_record(current, new_record)
        assert current.is_ready()


def test_only_coordinator_removes_previous_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = service_config(tmp_path, replicas=2)
    monkeypatch.setenv(REPLICA_INDEX_ENV, "1")
    worker = AgentRolloutRole(str(config))
    ready = worker.output / "service-ready.json"
    ready.write_text("{}")
    launch_id = uuid4().hex
    worker.prepare_service(launch_id)
    assert ready.exists()
    monkeypatch.setenv(REPLICA_INDEX_ENV, "0")
    coordinator = AgentRolloutRole(str(config))
    try:
        coordinator.prepare_service(launch_id)
        assert not ready.exists()
        coordinator.prepare_service(launch_id)
        assert not ready.exists()
    finally:
        worker.close()
        coordinator.close()


def test_cached_connection_does_not_hide_process_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with owned_role(tmp_path, monkeypatch) as (role, _):
        assert role.is_ready()
        assert role.process is not None and role.process.stdin is not None
        role.process.stdin.close()
        role.process.wait(timeout=10)
        with pytest.raises(RuntimeError, match="exited"):
            role.is_ready()


@pytest.mark.parametrize("outcome", ["ready", "timeout", "cancelled", "failed"])
def test_shared_rollout_startup_never_publishes_an_unready_connection(outcome, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cosmos_framework.posttrain.roles.rollout.serving import lifecycle

    rollout = Mock()
    workers = [SimpleNamespace(replica=0, rank=1), SimpleNamespace(replica=0, rank=0)]
    rollout.describe_worker.return_value.all.return_value = dict(enumerate(workers))
    rollout.is_ready.return_value.all.return_value = {0: outcome == "ready"}
    if outcome == "failed":
        rollout.is_ready.return_value.all.side_effect = RuntimeError("backend exited")
    monkeypatch.setattr(
        lifecycle,
        "TerminationWatch",
        lambda sentinel: SimpleNamespace(local_reason=lambda: "stop" if outcome == "cancelled" else None),
    )
    clock = iter([0, 2])
    monkeypatch.setattr(lifecycle.time, "monotonic", lambda: next(clock))
    if outcome == "ready":
        assert (
            lifecycle.start_rollout(rollout, 1, start_args=(17,))
            is rollout.serving_connection.return_value.result.return_value
        )
    else:
        error = {"timeout": TimeoutError, "cancelled": InterruptedError, "failed": RuntimeError}[outcome]
        with pytest.raises(error):
            lifecycle.start_rollout(rollout, 1, start_args=(17,))
        rollout.serving_connection.assert_not_called()
    assert rollout.start.call_args.args == ([workers[1], workers[0]], 17)
    rollout.close.assert_not_called()  # The existing driver owns cleanup, including after startup failure.


def test_final_readiness_check_observes_signal_during_role_start(monkeypatch):
    import signal
    from unittest.mock import Mock

    from cosmos_framework.posttrain.roles.rollout.serving.lifecycle import start_rollout

    handlers = {}
    monkeypatch.setattr(signal, "signal", lambda sig, handler: handlers.update({sig: handler}))
    rollout = Mock()
    rollout.describe_worker.return_value.all.return_value = {}
    rollout.start.return_value.all.side_effect = lambda: handlers[signal.SIGTERM](signal.SIGTERM, None)
    rollout.is_ready.return_value.all.return_value = {0: True}

    def check(connection, deadline, stop_reason):
        if reason := stop_reason():
            raise InterruptedError(reason)

    with pytest.raises(InterruptedError, match="signal SIGTERM"):
        start_rollout(rollout, 1, on_ready=check)

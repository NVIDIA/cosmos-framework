# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A proxy worker issues only session ids and credentials that name it, so the forwarder finds a session's worker from
either alone; the number of workers follows the sessions a service holds, and a node that cannot give each worker
and the forwarder a core refuses to start."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import processes
from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig, proxy_processes
from cosmos_framework.posttrain.roles.rollout.serving.families import Qwen36
from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.sharding import issue, session_owner, token_owner

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("workers", [1, 3, 8])
def test_issued_ids_and_credentials_name_their_worker(workers: int) -> None:
    for index in range(workers):
        for _ in range(20):
            session_id, token = issue(index, workers)
            assert re.fullmatch(r"[0-9a-f]{32}", session_id)
            assert session_owner(session_id, workers) == index
            assert token_owner(token, workers) == index


def test_issued_ids_spread_over_every_residue_and_a_malformed_id_goes_to_worker_zero() -> None:
    seen = {session_owner(issue(index, 8)[0], 8) for index in range(8)}
    assert seen == set(range(8))
    assert session_owner("not-hex", 8) == 0
    with pytest.raises(ValueError, match="not one of 4"):
        issue(4, 4)


def test_a_session_takes_the_credentials_its_worker_issued() -> None:
    family = object.__new__(Qwen36)
    session_id, token = issue(2, 5)
    session = Session({"task_id": "t"}, family, "model", credentials=(session_id, token))
    assert (session.id, session.access_token) == (session_id, token)
    other = Session({"task_id": "t"}, family, "model")
    assert re.fullmatch(r"[0-9a-f]{32}", other.id) and other.access_token


@pytest.mark.parametrize(
    ("sessions", "per_process", "workers"),
    [(1, 64, 1), (64, 64, 1), (65, 64, 2), (512, 64, 8), (516, 64, 9), (2048, 64, 32), (9, 4, 3)],
)
def test_the_worker_count_follows_the_concurrent_sessions(sessions: int, per_process: int, workers: int) -> None:
    assert proxy_processes({"sessions_per_process": per_process}, sessions) == workers


def test_the_default_holds_64_sessions_per_worker() -> None:
    assert proxy_processes({}, 512) == 8


@pytest.mark.parametrize("per_process", [0, "64", True])
def test_an_invalid_sessions_per_process_is_refused(per_process: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        proxy_processes({"sessions_per_process": per_process}, 512)


def test_a_stored_worker_count_is_derived_again() -> None:
    # A frozen launch's service.json, which an automatic relaunch submits again, already holds ``processes``.
    assert proxy_processes({"processes": 3, "sessions_per_process": 64}, 512) == 8


@pytest.mark.parametrize("key", ["processes", "sessions_per_process"])
@pytest.mark.parametrize("value", [0, -1, 1.5, "2", None])
def test_serving_config_refuses_a_non_positive_integer_worker_setting(tmp_path: Path, key: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"serving.{key} must be a positive integer"):
        ServingConfig(
            model="m",
            revision="r",
            router_url="http://router",
            output_dir=str(tmp_path),
            admin_token_file=str(tmp_path / "admin"),
            worker_urls=("http://engine",),
            **{key: value},
        )


def test_a_node_without_a_core_per_worker_refuses_to_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "image.sqsh").touch()
    (tmp_path / "model").mkdir()
    output = tmp_path / "serving"
    (output / "private").mkdir(parents=True)
    (output / "private" / "backend.token").write_text("token\n")
    config = tmp_path / "service.json"
    config.write_text(
        json.dumps(
            {
                "proxy": {"model": "m", "revision": "main", "output_dir": str(output), "processes": 4},
                "runtime": {"image": str(tmp_path / "image.sqsh"), "model_path": str(tmp_path / "model")},
            }
        )
    )
    started: list[object] = []
    monkeypatch.setattr(patch_vllm, "apply_patch", lambda **_: started.append("patch"))
    monkeypatch.setattr(processes, "interface_ipv4", lambda _: "127.0.0.1")
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *a, **k: started.append(a))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    with pytest.raises(ValueError, match="need 5 cores; this node allows 4"):
        asyncio.run(processes.run_node(str(config), ["node-a"], 0, "launch"))
    assert started == []

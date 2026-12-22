# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``entrypoints/collect.py`` end to end on CPU with the example backend.

In-process, with several concurrent workers sharing one root, and across the simulator gateway.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid

import pytest
import yaml
from pydantic import ValidationError

from cosmos_framework.posttrain.config.collect import CollectConfig
from cosmos_framework.posttrain.entrypoints import collect

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_EXAMPLE = "cosmos_framework.posttrain.embodied.sims.example"


def _config(root, **sim) -> dict:
    return {
        "root": str(root),
        "sim": {"name": "example", "embodiment": "example", "preload": [_EXAMPLE], **sim},
        "rollout": {"name": "zero", "options": {"embodiment": "example", "action_dim": 7}},
        "plan": {"suite": "example", "tasks": ["demo"], "instances": list(range(6)), "max_steps": 8},
        "package": {"provenance": {"code_ref": "test"}},
    }


def _write(tmp_path, cfg: dict) -> str:
    path = tmp_path / f"collect-{uuid.uuid4().hex[:6]}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def _landed(root) -> list[str]:
    task_dir = os.path.join(root, "demo")
    return sorted(d for d in os.listdir(task_dir) if os.path.exists(os.path.join(task_dir, d, "READY")))


def test_an_in_process_run_lands_every_planned_episode_and_a_rerun_claims_nothing(tmp_path, capsys):
    root = tmp_path / "campaign"
    path = _write(tmp_path, _config(root))
    assert collect.main(["--config", path]) == 0
    assert _landed(root) == [f"demo_i{i:04d}_s0_a0" for i in range(6)]
    with open(root / "demo" / "demo_i0000_s0_a0" / "episode.json") as f:
        meta = json.load(f)
    assert (meta["code_ref"], meta["policy"], meta["cameras"]) == ("test", "zero", ["head"])

    capsys.readouterr()
    assert collect.main(["--config", path]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1].removeprefix("[collect] "))
    assert (summary["stopped"], summary["units_claimed"]) == ("complete", 0)


def test_concurrent_workers_share_one_root_and_land_each_episode_once(tmp_path):
    root = tmp_path / "campaign"
    path = _write(tmp_path, _config(root))
    cmd = [sys.executable, "-m", "cosmos_framework.posttrain.entrypoints.collect", "--config", path]
    workers = [
        subprocess.Popen(cmd, cwd=_REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(3)
    ]
    outputs = [w.communicate(timeout=240)[0] for w in workers]
    assert [w.returncode for w in workers] == [0, 0, 0], outputs
    claimed = [json.loads(o.strip().splitlines()[-1].removeprefix("[collect] "))["units_claimed"] for o in outputs]
    assert sum(claimed) == 6
    assert _landed(root) == [f"demo_i{i:04d}_s0_a0" for i in range(6)]
    assert len([n for n in os.listdir(root / "_work" / "claims") if n.endswith(".done")]) == 6


def test_a_run_through_the_gateway_lands_the_same_packages(tmp_path):
    base = "/dev/shm" if os.path.isdir("/dev/shm") else str(tmp_path)
    sock = os.path.join(base, f"collect-{uuid.uuid4().hex[:8]}.sock")
    server = subprocess.Popen(
        [sys.executable, "-u", "-m", "cosmos_framework.posttrain.roles.env.sim_server", "--socket", sock, "--listen"],
        cwd=_REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60
        while not os.path.exists(sock):
            assert server.poll() is None, server.stdout.read()
            assert time.monotonic() < deadline, "sim_server never bound its socket"
            time.sleep(0.05)
        root = tmp_path / "campaign"
        gateway = {"attach": True, "rendezvous": "connect", "socket": sock, "start_timeout_s": 30}
        assert collect.main(["--config", _write(tmp_path, _config(root, transport="gateway", gateway=gateway))]) == 0
        assert _landed(root) == [f"demo_i{i:04d}_s0_a0" for i in range(6)]
    finally:
        server.kill()
        server.wait(timeout=30)
        if os.path.exists(sock):
            os.unlink(sock)


def test_dry_run_prints_the_plan_without_touching_the_root(tmp_path, capsys):
    root = tmp_path / "campaign"
    assert collect.main(["--config", _write(tmp_path, _config(root)), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "6 units / 6 episodes" in out and not root.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sim": {"name": "example", "embodiment": "example", "transport": "gateway"}}, "sim.gateway is required"),
        ({"plan": {"suite": "s", "tasks": ["a", "b"], "instances": {"a": [0]}, "max_steps": 4}}, "no entry for tasks"),
        ({"workers": 3}, "Extra inputs are not permitted"),
    ],
)
def test_an_inconsistent_config_is_refused_at_load(tmp_path, change, message):
    with pytest.raises(ValidationError, match=message):
        CollectConfig.model_validate({**_config(tmp_path), **change})


def test_the_content_digest_covers_what_an_episode_contains_and_nothing_worker_local(tmp_path):
    base = CollectConfig.model_validate(_config(tmp_path))

    def digest(**change) -> str:
        cfg = _config(tmp_path)
        for section, values in change.items():
            cfg[section] = {**cfg.get(section, {}), **values} if isinstance(values, dict) else values
        return CollectConfig.model_validate(cfg).content_sha()

    assert (
        digest(root=str(tmp_path / "elsewhere"), lease={"lease_seconds": 60}, run={"wall_s": 5}) == base.content_sha()
    )
    assert digest(sim={"preload": []}, package={"encode_threads": 8}) == base.content_sha()
    assert (
        digest(rollout={"options": {"embodiment": "example", "action_dim": 7, "checkpoint": "b"}}) != base.content_sha()
    )
    assert digest(sim={"options": {"lighting": "dim"}}) != base.content_sha()
    assert digest(package={"video_crf": 20}) != base.content_sha()


def test_two_workers_with_different_checkpoints_refuse_to_share_a_root(tmp_path):
    root = tmp_path / "campaign"
    assert collect.main(["--config", _write(tmp_path, _config(root))]) == 0
    other = _config(root)
    other["package"]["provenance"]["checkpoint"] = "other"
    with pytest.raises(ValueError, match="plan mismatch.*content config"):
        collect.run(CollectConfig.model_validate(other))


def test_a_task_name_that_is_not_one_path_component_is_refused_at_load(tmp_path):
    cfg = _config(tmp_path)
    cfg["plan"]["tasks"] = ["../escape"]
    with pytest.raises(ValidationError, match="not a safe path component"):
        CollectConfig.model_validate(cfg)


def test_the_folder_filed_packages_live_in_is_not_a_task_name(tmp_path):
    cfg = _config(tmp_path)
    cfg["plan"]["tasks"] = ["packages"]
    with pytest.raises(ValidationError, match="the folder reconcile files packages into"):
        CollectConfig.model_validate(cfg)


def test_workers_with_a_campaign_store_share_no_filesystem(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from cosmos_framework.posttrain.embodied.sinks.objindex import IndexEntry
    from cosmos_framework.posttrain.roles.env import collector
    from cosmos_framework.posttrain.tests.helpers.campaign_store_fake import FakeCampaignStore

    store = FakeCampaignStore()
    built: list[dict] = []
    monkeypatch.setattr(collector, "_build_store", lambda **kw: built.append(kw) or store)
    configs = []
    for worker in ("a", "b"):
        cfg = {**_config(tmp_path / f"scratch-{worker}"), "store": {"uri": "s3://bucket/campaign"}}
        configs.append(_write(tmp_path, cfg))
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda path: collect.main(["--config", path]), configs)) == [0, 0]

    assert built == [{"uri": "s3://bucket/campaign"}] * 2
    entries = [IndexEntry.from_bytes(store.read(k)) for k in store.keys("_index/")]
    assert sorted(e.package_id for e in entries) == [f"demo_i{i:04d}_s0_a0" for i in range(6)]
    assert len([k for k in store.keys("_work/claims/") if k.endswith(".done")]) == 6
    assert not any((tmp_path / f"scratch-{w}" / "_work").exists() for w in "ab"), "no claim lives on local disk"


def test_per_task_lanes_run_as_lockstep_batches_within_the_simulators_ceiling(tmp_path):
    root = tmp_path / "campaign"
    cfg = _config(root, options={"n_lanes": 2})
    cfg["plan"] = {**cfg["plan"], "tasks": ["demo", "solo"], "num_envs": {"demo": 2, "solo": 1}}
    assert collect.main(["--config", _write(tmp_path, cfg)]) == 0
    with open(root / "demo" / "demo_i0000_s0_a0" / "episode.json") as f:
        assert json.load(f)["num_envs"] == 2
    with open(root / "solo" / "solo_i0000_s0_a0" / "episode.json") as f:
        assert json.load(f)["num_envs"] == 1

    cfg["plan"]["num_envs"] = {"demo": 3, "solo": 1}
    with pytest.raises(ValueError, match="max_lanes=2"):
        collect.main(["--config", _write(tmp_path, {**cfg, "root": str(tmp_path / "other")})])


def test_lanes_of_tasks_outside_the_plan_do_not_widen_the_batch(tmp_path):
    cfg = _config(tmp_path)
    cfg["plan"] = {**cfg["plan"], "tasks": ["demo"], "num_envs": {"demo": 1, "unplanned": 4}}
    assert CollectConfig.model_validate(cfg).max_lanes() == 1


def test_a_crashed_simulator_is_restarted_and_the_campaign_still_completes(tmp_path, monkeypatch):
    from cosmos_framework.posttrain.roles.env.sim_server import FAULT_AFTER_ACTS_ENV, FAULT_MARKER_ENV

    base = "/dev/shm" if os.path.isdir("/dev/shm") else str(tmp_path)
    sock = os.path.join(base, f"collect-{uuid.uuid4().hex[:8]}.sock")
    env = {**os.environ, FAULT_AFTER_ACTS_ENV: "3", FAULT_MARKER_ENV: str(tmp_path / "fired")}
    log = open(tmp_path / "supervisor.log", "w")  # a file, not a pipe: nothing drains a pipe while collect runs
    supervisor = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "cosmos_framework.posttrain.roles.env.sim_supervisor",
            "--socket",
            sock,
            "--sim-module",
            "cosmos_framework.posttrain.roles.env.sim_server",
            "--sim-listen",
            "--max-restarts",
            "1",
            "--unproductive-s",
            "0",
        ],
        cwd=_REPO,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60
        while not os.path.exists(sock):
            assert supervisor.poll() is None, (tmp_path / "supervisor.log").read_text()
            assert time.monotonic() < deadline, "the supervised simulator never bound its socket"
            time.sleep(0.05)
        root = tmp_path / "campaign"
        gateway = {"attach": True, "rendezvous": "connect", "socket": sock, "start_timeout_s": 60, "restart_budget": 1}
        assert collect.main(["--config", _write(tmp_path, _config(root, transport="gateway", gateway=gateway))]) == 0
        assert (tmp_path / "fired").exists(), "the injected crash never fired"
        assert _landed(root) == [f"demo_i{i:04d}_s0_a0" for i in range(6)]
    finally:
        supervisor.send_signal(signal.SIGTERM)
        supervisor.wait(timeout=60)
        log.close()
        if os.path.exists(sock):
            os.unlink(sock)
    assert "restarting as generation 1" in (tmp_path / "supervisor.log").read_text()

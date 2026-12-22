# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``sim_supervisor``: restarts under one session, the restart budget, the dead-card breaker, teardown."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

from cosmos_framework.posttrain.roles.env.sim_supervisor import SimSupervisor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_SCRIPTED = "cosmos_framework.posttrain.tests.helpers.scripted_sim"


@pytest.fixture
def scripted(tmp_path, monkeypatch):
    log = tmp_path / "starts.log"
    monkeypatch.setenv("SCRIPTED_SIM_LOG", str(log))
    monkeypatch.chdir(_REPO)

    def starts() -> list[tuple[str, int]]:
        return [(s, int(g)) for s, g, _ in (line.split() for line in log.read_text().splitlines())]

    return starts


def _supervisor(**kw) -> SimSupervisor:
    return SimSupervisor("/dev/null", _SCRIPTED, **kw)


def test_a_crash_is_restarted_under_the_same_session_and_a_clean_exit_is_not(scripted, monkeypatch):
    monkeypatch.setenv("SCRIPTED_SIM_EXITS", "9,0")
    assert _supervisor(max_restarts=5, unproductive_s=0).run() == 0
    (session, _), (same, _) = starts = scripted()
    assert [g for _, g in starts] == [0, 1] and session == same


def test_the_restart_budget_bounds_restarts(scripted, monkeypatch):
    monkeypatch.setenv("SCRIPTED_SIM_EXITS", "9")
    assert _supervisor(max_restarts=2, unproductive_s=0).run() == 9
    assert [g for _, g in scripted()] == [0, 1, 2]


def test_a_card_that_never_lives_long_enough_stops_before_the_budget(scripted, monkeypatch):
    monkeypatch.setenv("SCRIPTED_SIM_EXITS", "11")
    assert _supervisor(max_restarts=50, unproductive_s=60, max_unproductive=3).run() == 11
    assert len(scripted()) == 3


def test_sigterm_takes_the_whole_simulator_group_down(tmp_path, scripted, monkeypatch):
    grandchild = tmp_path / "grandchild.pid"
    monkeypatch.setenv("SCRIPTED_SIM_EXITS", "0")
    monkeypatch.setenv("SCRIPTED_SIM_SLEEP_S", "600")
    monkeypatch.setenv("SCRIPTED_SIM_GRANDCHILD", str(grandchild))
    sup = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "cosmos_framework.posttrain.roles.env.sim_supervisor",
            "--socket",
            "/dev/null",
            "--sim-module",
            _SCRIPTED,
        ],
        cwd=_REPO,
    )
    deadline = time.monotonic() + 60
    while not (grandchild.exists() and grandchild.read_text()):
        assert time.monotonic() < deadline, "the scripted simulator never started its child"
        time.sleep(0.05)
    pid = int(grandchild.read_text())
    sup.send_signal(signal.SIGTERM)
    assert sup.wait(timeout=60) == 128 + signal.SIGTERM
    deadline = time.monotonic() + 10
    while os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
        assert time.monotonic() < deadline, "the simulator's own child survived the supervisor's SIGTERM"
        time.sleep(0.05)


def _wait_gone(pid: int, what: str) -> None:
    deadline = time.monotonic() + 10
    while os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
        assert time.monotonic() < deadline, what
        time.sleep(0.05)


@pytest.mark.parametrize(
    ("exits", "kw"),
    [("0", {}), ("9", {"max_restarts": 0}), ("11", {"max_restarts": 5, "unproductive_s": 60, "max_unproductive": 1})],
    ids=["clean-exit", "budget-spent", "breaker"],
)
def test_a_terminal_exit_takes_the_simulators_helpers_down(tmp_path, scripted, monkeypatch, exits, kw):
    grandchild = tmp_path / "grandchild.pid"
    monkeypatch.setenv("SCRIPTED_SIM_EXITS", exits)
    monkeypatch.setenv("SCRIPTED_SIM_GRANDCHILD", str(grandchild))
    assert _supervisor(**kw).run() == int(exits)
    _wait_gone(int(grandchild.read_text()), "a helper outlived the supervisor's last simulator")


def test_an_orphaned_supervisor_kills_a_helper_that_ignores_sigterm_before_it_exits(tmp_path, scripted, monkeypatch):
    grandchild = tmp_path / "grandchild.pid"
    monkeypatch.setenv("SCRIPTED_SIM_EXITS", "0")
    monkeypatch.setenv("SCRIPTED_SIM_SLEEP_S", "600")
    monkeypatch.setenv("SCRIPTED_SIM_GRANDCHILD", str(grandchild))
    monkeypatch.setenv("SCRIPTED_SIM_GRANDCHILD_IGNORES_TERM", "1")
    argv = [sys.executable, "-m", "cosmos_framework.posttrain.roles.env.sim_supervisor", "--socket", "/dev/null"]
    argv += ["--sim-module", _SCRIPTED, "--term-grace-s", "1"]
    parent = subprocess.Popen(
        [sys.executable, "-c", f"import subprocess, time; subprocess.Popen({argv!r}); time.sleep(600)"], cwd=_REPO
    )
    try:
        deadline = time.monotonic() + 60
        while not (grandchild.exists() and grandchild.read_text()):
            assert time.monotonic() < deadline, "the scripted simulator never started its child"
            time.sleep(0.05)
        parent.kill()
        parent.wait()
        _wait_gone(int(grandchild.read_text()), "a SIGTERM-ignoring helper outlived its orphaned supervisor")
    finally:
        parent.kill()
        if grandchild.exists() and grandchild.read_text():
            try:
                os.kill(int(grandchild.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass

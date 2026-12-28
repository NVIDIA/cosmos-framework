# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A simulator that dies between calls is re-dialled; one that reported a failure is not."""

from __future__ import annotations

import socket
import threading

import pytest

from cosmos_framework.posttrain.embodied.wire import PeerGone, WireError, recv_frame, send_frame
from cosmos_framework.posttrain.roles.env.sim_gateway import SimGatewayBody

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _replacement() -> socket.socket:
    """A live simulator: answers one ``run`` with a result."""
    ours, theirs = socket.socketpair()

    def serve() -> None:
        assert recv_frame(theirs)["kind"] == "run"
        send_frame(theirs, "result", {"result": {"units": 1}})
        theirs.close()

    threading.Thread(target=serve, daemon=True).start()
    return ours


def _gateway(sock: socket.socket, budget: int) -> tuple[SimGatewayBody, list[bool]]:
    gateway = object.__new__(SimGatewayBody)
    gateway._closed, gateway._proc, gateway._seg = False, None, None
    gateway._sock, gateway._restart_budget = sock, budget
    reattached: list[bool] = []

    def reattach():
        reattached.append(True)
        gateway._sock = _replacement()

    gateway.reattach = reattach
    return gateway, reattached


def test_a_simulator_that_died_before_the_next_run_frame_spends_the_restart_budget():
    ours, theirs = socket.socketpair()
    theirs.close()
    gateway, reattached = _gateway(ours, budget=1)
    assert gateway.run_from_source([]) == {"units": 1, "gateway_reattaches": 1}
    assert reattached == [True]


def test_without_budget_a_send_side_death_is_reported_as_peer_gone():
    ours, theirs = socket.socketpair()
    theirs.close()
    gateway, reattached = _gateway(ours, budget=0)
    with pytest.raises(PeerGone, match="closed the connection while sending 'run_from_source'"):
        gateway.run_from_source([])
    assert reattached == []


def test_a_simulator_that_reported_its_failure_before_closing_is_not_restarted():
    ours, theirs = socket.socketpair()
    send_frame(theirs, "error", {"error": "ValueError: bad scene"})
    theirs.close()
    gateway, reattached = _gateway(ours, budget=1)
    with pytest.raises(WireError, match="bad scene") as raised:
        gateway.run_from_source([])
    assert not isinstance(raised.value, PeerGone) and reattached == []

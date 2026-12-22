# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A simulator from another build is refused at ``hello``, before it is asked to build anything."""

from __future__ import annotations

import socket

import pytest

from cosmos_framework.posttrain.embodied.wire import WIRE_VERSION, WireError, WireTimeout, recv_frame, send_frame
from cosmos_framework.posttrain.roles.env.sim_gateway import SimGatewayBody

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


#: The last version whose child config had no ``store``: such a simulator must fail at ``hello``,
#: not later while building its body.
_BEFORE_STORE = 10


@pytest.mark.parametrize("peer", [_BEFORE_STORE, WIRE_VERSION + 1], ids=["before-store", "newer"])
def test_a_simulator_speaking_another_wire_version_is_refused_at_hello(peer):
    ours, theirs = socket.socketpair()
    gateway = object.__new__(SimGatewayBody)
    gateway._sock = ours
    killed = []
    gateway._kill_child = lambda: killed.append(True)
    send_frame(theirs, "hello", {"wire_version": peer})
    with pytest.raises(WireError, match=f"wire version {peer}.*different builds"):
        gateway._handshake()
    assert killed == [True]
    theirs.settimeout(0.2)
    with pytest.raises(WireTimeout):
        recv_frame(theirs)  # no `configure` was sent
    ours.close()
    theirs.close()

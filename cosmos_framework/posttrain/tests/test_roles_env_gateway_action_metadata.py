# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Action diagnostics survive the real socket/shared-memory policy boundary."""

from __future__ import annotations

import socket
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.rollouts.zero import ZeroRollout
from cosmos_framework.posttrain.embodied.wire import Segment, recv_frame
from cosmos_framework.posttrain.roles.env.sim_gateway import SimGatewayBody
from cosmos_framework.posttrain.roles.env.sim_server import _RemotePolicy

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class CaptionedZeroRollout:
    """Reference zero policy with per-observation caption diagnostics."""

    def __init__(self, captioned_lanes: set[int]) -> None:
        self.policy = ZeroRollout(action_dim=7, horizon=4)
        self.captioned_lanes = captioned_lanes

    def act(self, observations: Sequence[Mapping[str, Any]]) -> list[Any]:
        chunks = self.policy.act(observations)
        return [
            {
                "actions": chunk,
                "policy_info": {
                    "dense_caption": obs["instruction"],
                    "dense_caption_record": {"query": np.int64(lane), "accepted": True},
                },
            }
            if lane in self.captioned_lanes
            else chunk
            for lane, (obs, chunk) in enumerate(zip(observations, chunks, strict=True))
        ]


@pytest.mark.parametrize("captioned_lanes", [set(), {0, 1}, {1}], ids=["plain", "captions", "mixed"])
def test_action_envelopes_cross_the_gateway(captioned_lanes: set[int]) -> None:
    gateway_socket, simulator_socket = socket.socketpair()
    gateway_socket.settimeout(3)
    simulator_socket.settimeout(3)
    segment = Segment.create(4096)
    gateway = object.__new__(SimGatewayBody)
    gateway._sock, gateway._seg = gateway_socket, segment
    remote = _RemotePolicy(simulator_socket, segment)
    policy = CaptionedZeroRollout(captioned_lanes)
    observations = [{"instruction": text} for text in ("Pick up the banana.", "Place it in the bowl.")]
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(remote.act, observations)
            frame = recv_frame(gateway_socket)
            assert frame["kind"] == "act"
            gateway._answer_act(frame, policy)
            outputs = pending.result(timeout=3)
        assert len(outputs) == len(observations)
        # A subsequent query reuses shared memory; returned chunks must own their bytes.
        segment.write_arrays("act", {str(i): np.ones((4, 7), dtype=np.float32) for i in range(len(outputs))})
        for lane, output in enumerate(outputs):
            if lane in captioned_lanes:
                assert isinstance(output, dict)
                assert output["policy_info"]["dense_caption"] == observations[lane]["instruction"]
                assert output["policy_info"]["dense_caption_record"] == {"query": lane, "accepted": True}
                action = output["actions"]
            else:
                action = output
            assert isinstance(action, np.ndarray)
            assert action.shape == (4, 7)
            np.testing.assert_array_equal(action, np.zeros((4, 7), dtype=np.float32))
    finally:
        gateway_socket.close()
        simulator_socket.close()
        segment.close()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Driver-side startup shared by token and structured-model rollout groups."""

import time

from cosmos_framework.posttrain.control.termination import TerminationWatch


def start_rollout(
    rollout,
    startup_timeout: float,
    sentinel: str | None = None,
    *,
    start_args: tuple = (),
    on_ready=None,
):
    """Start already-bound roles and wait for readiness. The caller owns final cleanup.

    An optional final readiness check receives the connection, startup deadline and cancellation probe.
    Its result is returned to the caller.

    Role-specific preparation (such as a token service's launch ID and training seed)
    remains with its owner. No platform resources or new Ray runtime are created here.
    """
    watch = TerminationWatch(sentinel)
    deadline = time.monotonic() + startup_timeout
    endpoints = sorted(rollout.describe_worker().all().values(), key=lambda endpoint: (endpoint.replica, endpoint.rank))
    rollout.start(endpoints, *start_args).all()
    while not all(rollout.is_ready().all().values()):
        if reason := watch.local_reason():
            raise InterruptedError(reason)
        if time.monotonic() >= deadline:
            raise TimeoutError("rollout service did not become ready")
        time.sleep(1)
    connection = rollout.serving_connection().result()
    if on_ready is None:
        return connection
    return on_ready(connection, deadline, watch.local_reason)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Client of the reverse-poll MCP broker (``sim_broker.py``): the MCP counterpart of ``client.py``.

- `acquire()`: ask the broker for an EAI 3.0a MCP simulator slot; returns once it is ready.
- `release()`: grade the episode on the worker, free the slot, and return the grading result.

The returned simulator has the same keys ``SimulatorPoolMixin`` reads from ``client.acquire`` (``id``,
``address``, ``worker``, ``gpu``), so both transports share one environment lifecycle. ``address`` is the
broker's MCP data plane for the slot; it is reached through a bridge that holds the broker token, never
from the agent's sandbox directly.
"""

import json
import os
import random
import time
import urllib.error
import urllib.request
import uuid

from cosmos_framework.posttrain.simulator_pool.client import MARGIN, PENDING, RESULT_TIMEOUT, say

# What a broker request may carry; anything else a request function returns is the address transport's.
REQUEST_KEYS = (
    "worker_group",
    "task_name",
    "task_archive_b64",
    "parameters",
    "wall_seconds",
    "on_release_timeout",
    "gpu_memory_mib",
    "cpu_memory_mib",
    "open_timeout_s",
    "trial_controls",  # the trial's TRIAL_CONTROLS, set in its simulator's environment
    "simulator_sha256",  # a pool-topology task's declared simulator/ digest, checked by the worker
    "graded_in_sandbox",  # the release returns the native finalize-sim payload for the task's own test.sh
    "primary_reward",  # the task's configured primary reward.json metric, when it is not ``reward``
)
# Upper bound on one MCP call (a move) the broker waits for, shared by the broker's ``call_timeout_s`` (rejected
# above it) and the release wait below, so a configured move timeout can never outlast the client's release.
MAX_MOVE_TIMEOUT_S = 900.0
# What the broker adds to ``on_release_timeout`` for the worker's release (grading) command.
RELEASE_GRADING_MARGIN_S = 60.0
_ATTEMPTS = 6
POLL_SECONDS = 2.0  # initial status query interval while a request waits in the broker's queue or boots
POLL_MAX_SECONDS = 10.0  # capped jittered backoff prevents thundering-herd polling at 1,000+ concurrent trials


def _poll_delay(attempt: int) -> float:
    base = min(POLL_MAX_SECONDS, POLL_SECONDS * (1.5 ** min(attempt, 6)))
    return base * random.uniform(0.8, 1.2)


def token_from_env(token: str | None = None) -> str | None:
    return token or os.environ.get("SIM_BROKER_TOKEN") or None


def call(method: str, url: str, token: str | None, body: dict | None = None, timeout: float = 60) -> dict:
    """One JSON request to the broker; ``Connection: close`` keeps no idle socket per waiting trial."""
    headers = {"Content-Type": "application/json", "User-Agent": "simpool-env/1.0", "Connection": "close"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.loads(answer.read())


def _retrying(method: str, url: str, token: str | None, body: dict | None, timeout: float, deadline: float) -> dict:
    """Retry transport errors (never HTTP errors) until ``deadline``; safe for POST by its idempotency key."""
    for attempt in range(_ATTEMPTS):
        try:
            return call(method, url, token, body, timeout=max(5.0, min(timeout, deadline - time.monotonic())))
        except urllib.error.HTTPError:
            raise
        except OSError as failure:
            if attempt == _ATTEMPTS - 1 or time.monotonic() + 1.0 >= deadline:
                raise
            say(f"{method} {url}: the broker did not answer ({failure}); asking again")
            time.sleep(min(0.5 * (attempt + 1), max(0.0, deadline - time.monotonic() - 1.0)))
    raise AssertionError("unreachable")


def acquire(broker_url: str, *, token: str | None = None, timeout: float = 3600, **request) -> dict:
    """Request a slot (``POST /simulators``, answered at once) and poll until it is ready.

    ``timeout`` bounds the queue wait plus the simulator's boot (the trial's start limit, tracked change). On failure or
    timeout the slot is released before raising, so its GPU and CPU memory reservations never leak.
    """
    unknown = sorted(set(request) - set(REQUEST_KEYS))
    if unknown:
        raise ValueError(f"the MCP broker does not take {unknown}")
    token = token_from_env(token)
    broker_url = broker_url.rstrip("/")
    deadline = time.monotonic() + timeout
    body = {key: value for key, value in request.items() if value is not None}
    body["idempotency_key"] = uuid.uuid4().hex  # a retried POST after a lost answer gets the same slot
    simulator = _retrying("POST", f"{broker_url}/simulators", token, body, 60, deadline)
    try:
        poll_idx = 0
        while simulator["state"] in PENDING:
            if time.monotonic() > deadline:
                raise TimeoutError(f"no MCP simulator within {timeout:.0f} s (last state: {simulator['state']})")
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(_poll_delay(poll_idx), remaining))
            poll_idx += 1
            try:
                simulator = call("GET", f"{broker_url}/simulators/{simulator['id']}", token)
            except urllib.error.HTTPError:
                raise
            except OSError as failure:
                say(f"MCP simulator {simulator['id']}: the broker did not answer ({failure}); asking again")
        if simulator["state"] != "ready":
            raise RuntimeError(
                f"the broker could not start a simulator: {simulator['state']}: {simulator.get('error')}"
            )
    except BaseException:
        try:
            release(broker_url, simulator["id"], token=token, timeout=60)
        except Exception as failure:
            say(f"MCP simulator {simulator['id']}: releasing it failed too ({failure})")
        raise
    return {
        "id": simulator["id"],
        "state": simulator["state"],
        "address": f"{broker_url}/simulators/{simulator['id']}/http",
        "worker": simulator.get("worker_id"),
        "slot": simulator.get("slot"),
        "start_s": simulator.get("start_s"),
    }


def release(
    broker_url: str,
    simulator_id: str,
    *,
    token: str | None = None,
    timeout: float | None = None,
    on_release_timeout: float | None = None,
) -> dict:
    """Grade and free the slot; returns ``{id, state, result, error}`` as ``client.release`` does."""
    # The broker first drains an in-flight move (at most MAX_MOVE_TIMEOUT_S), then grades within
    # on_release_timeout + RELEASE_GRADING_MARGIN_S; MARGIN covers the HTTP round trips.
    wait = timeout or ((on_release_timeout or RESULT_TIMEOUT) + MAX_MOVE_TIMEOUT_S + RELEASE_GRADING_MARGIN_S + MARGIN)
    url = f"{broker_url.rstrip('/')}/simulators/{simulator_id}"
    return _retrying("DELETE", url, token_from_env(token), None, wait, time.monotonic() + wait)

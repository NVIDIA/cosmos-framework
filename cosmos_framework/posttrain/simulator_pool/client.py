# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Client of the simulator pool: what a job calls to use one.

- `acquire()`: ask the pool to start a simulator on a GPU; returns its address.
- `release()`: stop it and free its GPU memory.
- `status()`: see the pool's queue and each GPU's reservations and usage.
"""

import base64
import hashlib
import hmac
import io
import json
import os
import secrets
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

# Seconds a simulator's `on_release` command may take unless its request says otherwise.
RESULT_TIMEOUT = 600
# A release waits that long and this much more: the pool for its worker, and a trial as much again for the pool.
MARGIN = 300
# A simulator in one of these states is not yet the caller's to use.
PENDING = ("waiting", "starting")


def say(message: str) -> None:
    print(f"pool: {message}", file=sys.stderr, flush=True)


def signature(token: str, method: str, path: str, body: bytes, stamp: str | None = None) -> str:
    """Sign a request with `token`, which is not sent: reading a request does not let anyone make another.

    `stamp` is the time and a random part. A server accepts a signature once, and only a recent one.
    """
    stamp = stamp or f"{time.time():.0f}-{secrets.token_hex(8)}"
    signed = hmac.new(token.encode(), "\n".join((method, path, stamp, "")).encode() + body, hashlib.sha256)
    return f"{stamp}-{signed.hexdigest()}"


def call(method: str, url: str, token: str | None, body: dict | None = None, timeout: float = 60) -> dict:
    """Send an HTTP request to the pool or a worker and decode the JSON response."""
    # named: the gateway of a Lepton endpoint refuses urllib's own User-Agent
    headers = {"Content-Type": "application/json", "User-Agent": "simulator-pool"}
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    if token:
        request.add_header("Authorization", "Signature " + signature(token, method, request.selector, data or b""))
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.loads(answer.read())


def _token(token: str | None) -> str | None:
    return token or os.environ.get("SIMULATOR_POOL_TOKEN") or None


class Acquired(dict):
    """Simulator details, including `id`, `address`, `gpu`, and `state`.

    Exiting a `with` block releases the simulator. On normal exit, this dict also
    includes the final status and `result`.
    """

    def __init__(
        self, simulator: dict, pool_url: str, token: str | None, on_release_timeout: float | None = None
    ) -> None:
        super().__init__(simulator)
        self._pool_url, self._token, self._on_release_timeout = pool_url, token, on_release_timeout

    def wait(self, timeout: float = 7200, poll: float = 5) -> "Acquired":
        """Poll until the simulator leaves `ready`, then return this updated dict.

        Check `exit_code` when the state is `exited`. Raise `TimeoutError` after `timeout` seconds.
        """
        deadline = time.monotonic() + timeout
        while self["state"] == "ready":
            if time.monotonic() > deadline:
                raise TimeoutError(f"simulator {self['id']} still runs after {timeout:.0f} s")
            time.sleep(poll)
            try:
                self.update(call("GET", f"{self._pool_url}/simulators/{self['id']}", self._token))
            except urllib.error.HTTPError:
                raise
            except OSError as failure:
                say(f"simulator {self['id']}: the pool did not answer ({failure}); asking again")
        return self

    def __enter__(self) -> "Acquired":
        return self

    def __exit__(self, failure: type[BaseException] | None, *_: object) -> None:
        if failure is None:
            self.update(
                release(self._pool_url, self["id"], token=self._token, on_release_timeout=self._on_release_timeout)
            )
            return
        try:  # the caller hears of what failed inside; the pool is still asked to release, without waiting long
            release(self._pool_url, self["id"], token=self._token, timeout=60)
        except Exception as release_failure:
            say(f"simulator {self['id']}: releasing it failed too ({release_failure})")


def acquire(
    pool_url: str,
    *,
    command: list[str],
    gpu_memory_mib: int | None = None,
    cpu_memory_mib: int | None = None,
    health_path: str | None = None,
    on_release: list[str] | None = None,
    on_release_timeout: float | None = None,
    files: str | None = None,
    worker_group: str = "",
    token: str | None = None,
    timeout: float = 3600,
    poll: float = 5,
) -> Acquired:
    """Start a simulator and return its details. Use `with` for automatic release.

    - `command`: Program and arguments to run on the worker with `CUDA_VISIBLE_DEVICES` set.
    - `gpu_memory_mib`: Peak memory to reserve for scheduling, not a runtime limit.
      Omit to reserve the entire GPU.
    - `cpu_memory_mib`: Peak CPU memory (RAM) to reserve for scheduling, not a runtime limit. A simulator starts only on a worker whose CPU memory has that much undeclared, and
      waits until one has. Omit to reserve none.
    - `health_path`: HTTP path (e.g. `/health`) the worker polls on the simulator's port until it
      returns 2xx. Omit to return as soon as the process starts.
    - `on_release`: Command the worker runs once in the simulator's directory on release, before it
      stops the simulator. Its output becomes `result`.
    - `on_release_timeout`: Seconds `on_release` may take before the worker stops it. Default 600.
    - `files`: Archive from `pack()` to extract into the simulator's directory before startup.
    - `worker_group`: Use only workers started with the same `--worker-group`.

    The worker expands `{port}`, `{gpu}`, `{directory}`, and `{id}` in `command` and `on_release`.
    On startup failure or timeout, request cancellation and raise `RuntimeError` or `TimeoutError`.
    """
    if health_path is not None and (not health_path.startswith("/") or health_path.startswith("//")):
        raise ValueError("health_path must be a path such as '/health', not a URL")
    token = _token(token)
    request = {
        "command": command,
        "gpu_memory_mib": gpu_memory_mib,
        "cpu_memory_mib": cpu_memory_mib,
        # Keep the existing wire format. The worker fills in its assigned port and polls locally.
        "ready": "http://127.0.0.1:{port}" + health_path if health_path is not None else None,
        "on_release": on_release,
        "on_release_timeout": on_release_timeout,
        "files": files,
        "worker_group": worker_group or None,
    }
    simulator = call(
        "POST", f"{pool_url}/simulators", token, {key: value for key, value in request.items() if value is not None}
    )
    try:
        deadline = time.monotonic() + timeout
        while simulator["state"] in PENDING:
            if time.monotonic() > deadline:
                raise TimeoutError(f"no simulator within {timeout:.0f} s (last state: {simulator['state']})")
            time.sleep(poll)
            try:
                simulator = call("GET", f"{pool_url}/simulators/{simulator['id']}", token)
            except urllib.error.HTTPError:
                raise
            except OSError as failure:
                say(f"simulator {simulator['id']}: the pool did not answer ({failure}); asking again")
        if simulator["state"] not in ("ready", "exited"):
            raise RuntimeError(f"the pool could not start a simulator: {simulator['state']}: {simulator['error']}")
        return Acquired(simulator, pool_url, token, on_release_timeout)
    except BaseException:
        try:  # the pool counts the simulator's memory as taken until it is released
            release(pool_url, simulator["id"], token=token, timeout=60)
        except Exception as failure:
            say(f"simulator {simulator['id']}: releasing it failed too ({failure})")
        raise


def release(
    pool_url: str,
    simulator_id: str,
    *,
    token: str | None = None,
    timeout: float | None = None,
    on_release_timeout: float | None = None,
) -> dict:
    """Stop a simulator and return its final status and `result` (`None` without `on_release`).

    By default the call waits as long as the `on_release` command may take, plus a margin for each hop.
    Pass the request's `on_release_timeout`, if it set one, so that the wait covers it.
    """
    wait = timeout or (on_release_timeout or RESULT_TIMEOUT) + 2 * MARGIN
    return call("DELETE", f"{pool_url}/simulators/{simulator_id}", _token(token), timeout=wait)


def status(pool_url: str, *, token: str | None = None) -> dict:
    """Return the queue length, GPU reservations, and each worker's last reported metrics."""
    return call("GET", f"{pool_url}/status", _token(token))


def table(pool_status: dict) -> str:
    """Show requested memory, measured memory usage, and utilization for each GPU, and each worker's CPU memory."""

    def cell(value: object, unit: str = "") -> str:
        return "-" if value is None else f"{value}{unit}"

    rows = [("worker", "group", "gpu", "simulators", "declared / total MiB", "in use MiB", "busy")]
    notes = []
    for worker in pool_status["workers"]:
        for gpu in worker["gpus"]:
            declared = "whole GPU" if gpu["whole"] else cell(gpu["declared_mib"])
            rows.append(
                (
                    worker["name"],
                    worker["worker_group"] or "-",
                    str(gpu["gpu"]),
                    str(gpu["simulators"]),
                    f"{declared} / {cell(gpu['total_mib'])}",
                    cell(gpu["used_mib"]),
                    cell(gpu["busy_percent"], " %"),
                )
            )
        cpu = "" if worker["cpus_used"] is None else f"{worker['cpus_used']:.1f} of {worker['cpus']:.0f} CPUs busy, "
        memory = ""
        if worker.get("cpu_memory_mib") is not None:  # a pool of an earlier version reports none
            memory = (
                f"CPU memory {worker['declared_cpu_memory_mib']} declared / {worker['cpu_memory_mib']} MiB"
                f" ({cell(worker['cpu_memory_used_mib'])} in use), "
            )
        notes.append(f"{worker['name']}: {cpu}{memory}heard from {worker['seen_s_ago']:.0f} s ago, {worker['url']}")
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    lines = ["  ".join(text.ljust(width) for text, width in zip(row, widths)).rstrip() for row in rows]
    return "\n".join([*lines, *notes, f"waiting: {pool_status['waiting']}"])


def pack(directory: Path, names: list[str]) -> str:
    """Encode selected files or directories as a base64 archive for a request's `files`."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:xz") as archive:
        for name in names:
            archive.add(directory / name, name)
    return base64.b64encode(data.getvalue()).decode()


def pack_source(directory: Path, packages: Sequence[str]) -> str:
    """Pack Python packages relative to `directory`, including parent initializers but not tests."""
    names: set[str] = set()

    def collect(folder: Path) -> None:
        for entry in folder.iterdir():
            if entry.name.startswith((".", "__pycache__", "test")) or entry.name.endswith("_test.py"):
                continue
            if entry.is_dir():
                collect(entry)
            elif entry.suffix in (".py", ".json", ".yaml", ".yml", ".jinja"):  # code and the small files it reads
                names.add(str(entry.relative_to(directory)))

    for package in packages:
        collect(directory / package)
        for parent in Path(package).parents[:-1]:  # the packages above it
            init = parent / "__init__.py"
            if (directory / init).is_file():
                names.add(str(init))
    return pack(directory, sorted(names))


def unpack(text: str, directory: Path) -> None:
    """Extract an archive from `pack()` into `directory` using the tar data filter."""
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(text)), mode="r:xz") as archive:
        archive.extractall(directory, filter="data")

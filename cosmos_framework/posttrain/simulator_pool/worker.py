# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Start, monitor, and stop simulator processes on one machine, and report the machine's GPUs."""

import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from cosmos_framework.posttrain.simulator_pool.client import RESULT_TIMEOUT, say, unpack
from cosmos_framework.posttrain.simulator_pool.pool import (
    check_cpu_memory_capacity,
    check_cpu_memory_mib,
    check_gpu_capacity,
)

# A simulator in one of these states still holds its GPU memory, or may; every other state is final.
OPEN = ("starting", "ready", "exited", "releasing")


@dataclass
class PooledSimulator:
    """Track a simulator's process, assigned resources, and lifecycle state."""

    id: str
    launch: dict  # the request's command, ready, on_release, on_release_timeout and files
    gpu: int
    port: int
    gpu_memory_mib: int | None  # None: it has its GPU to itself
    cpu_memory_mib: int | None = None  # CPU memory it declared; None: none declared
    state: str = "starting"
    address: str | None = None
    error: str | None = None
    result: object = None
    exit_code: int | None = None  # how its command ended, if it ended by itself
    expires: float | None = None
    asked: float = field(default_factory=time.monotonic)
    ended: float | None = None  # when nothing of it was left on its GPU
    directory: Path | None = None
    start_s: float | None = None  # seconds it took to be up, once it is
    takes_start_slot: bool = True  # it has, or waits for, one of the worker's starts at once, until its start is over
    process: subprocess.Popen | None = field(default=None, repr=False)
    result_process: subprocess.Popen[str] | None = field(default=None, repr=False)
    gone: threading.Event = field(default_factory=threading.Event, repr=False)  # set when it holds nothing any more

    def view(self, host: str | None = None) -> dict:
        """Return status for the pool. `held` and `takes_start_slot` stay true until cleanup finishes."""
        return {
            "id": self.id,
            "state": self.state,
            "address": self.address,
            "host": host if self.address else None,
            "port": self.port,
            "gpu": self.gpu,
            "gpu_memory_mib": self.gpu_memory_mib,
            "cpu_memory_mib": self.cpu_memory_mib,
            "error": self.error,
            "exit_code": self.exit_code,
            "start_s": self.start_s,
            "takes_start_slot": self.takes_start_slot,
            "held": not self.gone.is_set(),
        }


class Worker:
    """Manage simulator processes, GPU reservations and CPU memory reservations on this machine."""

    def __init__(
        self,
        *,
        root: Path,
        first_port: int = 8100,
        host: str | None = None,
        gpus: list[int] | None = None,
        total_mib: dict[int, int] | None = None,
        cpu_memory_mib: int | None = None,
        start_timeout: float = 1800,
        release_timeout: float = 7200,
        poll: float = 2,
        starts_at_once: int | None = None,
        start_attempts: int = 2,
        worker_group: str = "",
        keep_ended: float = 600,
    ) -> None:
        """Configure a worker of `worker_group`. All durations are in seconds.

        - `root`, `first_port`: Create a directory per launch and assign the lowest free port
          starting at `first_port`.
        - `gpus`, `total_mib`: Override detected GPU indices and per-GPU memory capacity.
        - `cpu_memory_mib`: Override the detected CPU memory the simulators share (the container's limit).
        - `starts_at_once`: Limit concurrent launches, including any wait for `ready`.
        - `start_attempts`, `start_timeout`: Maximum attempts and readiness timeout per attempt.
        - `release_timeout`: How long a simulator can remain allocated after startup.
        - `keep_ended`: How long to retain records and directories after cleanup.
        """
        self.root = Path(root)
        self.host = host or socket.gethostname()
        self.worker_group = worker_group
        self.start_timeout, self.release_timeout, self.poll = start_timeout, release_timeout, poll
        self.keep_ended = keep_ended
        self.gpus = sorted(set(local_gpus() if gpus is None else gpus))
        known = gpu_total_mib() if total_mib is None else total_mib
        self.total_mib: dict[int, int | None] = {gpu: known.get(gpu) for gpu in self.gpus}
        self.cpu_memory_mib = cpu_memory_limit_mib() if cpu_memory_mib is None else cpu_memory_mib
        self.first_port = first_port
        self._lock = threading.Lock()
        self._simulators: dict[str, PooledSimulator] = {}
        self._closed = threading.Event()
        self.starts_at_once = starts_at_once or None
        self._turn = threading.BoundedSemaphore(starts_at_once) if starts_at_once else None
        self.start_attempts = max(1, start_attempts)
        self._cpu = (cpu_seconds(), time.monotonic())
        threading.Thread(target=self._watch, name="worker-watch", daemon=True).start()

    # What the pool asks of a worker: start, view, release. Each answers with the simulator's view.

    def start(
        self, simulator_id: str, gpu: int, gpu_memory_mib: int | None, launch: dict, cpu_memory_mib: int | None = None
    ) -> dict:
        """Reserve GPU and CPU memory and start the simulator asynchronously. Return its current status.

        `gpu_memory_mib=None` requires an unused GPU; `cpu_memory_mib=None` reserves no CPU memory. Raise
        `ValueError` if the worker is closing, the ID already exists, or the requested GPU, memory, or port
        is unavailable.
        """
        check_cpu_memory_mib(cpu_memory_mib)
        with self._lock:
            if self._closed.is_set():
                raise ValueError("the worker is closing")
            if gpu not in self.gpus:
                raise ValueError(f"no GPU {gpu}")
            if simulator_id in self._simulators:
                raise ValueError(f"simulator {simulator_id} was started before")
            held = [sim for sim in self._simulators.values() if not sim.gone.is_set()]
            reservations = [sim.gpu_memory_mib for sim in held if sim.gpu == gpu]
            check_gpu_capacity(gpu, self.total_mib[gpu], reservations, gpu_memory_mib)
            check_cpu_memory_capacity(self.cpu_memory_mib, [sim.cpu_memory_mib for sim in held], cpu_memory_mib)
            taken = {sim.port for sim in held}
            candidates = range(self.first_port, self.first_port + 4096)
            port = next((port for port in candidates if port not in taken and free(port)), None)
            if port is None:
                raise ValueError(f"no free port from {self.first_port} on")
            simulator = PooledSimulator(simulator_id, dict(launch), gpu, port, gpu_memory_mib, cpu_memory_mib)
            self._simulators[simulator_id] = simulator
        threading.Thread(
            target=self._start, args=(simulator,), name=f"worker-start-{simulator_id}", daemon=True
        ).start()
        return simulator.view(self.host)

    def view(self, simulator_id: str) -> dict:
        return self.simulator(simulator_id).view(self.host)

    def release(self, simulator_id: str, timeout: float | None = None) -> dict:
        """Stop the simulator and return its status and optional result.

        Run `on_release` before cleanup only if startup succeeded. During startup, wait up to
        30 seconds for cleanup. `held=True` means the GPU reservation remains active.
        `timeout` applies only to remote calls.
        """
        simulator = self.simulator(simulator_id)
        with self._lock:
            was_up, releasing = simulator.state in ("ready", "exited"), simulator.state == "releasing"
            if was_up:
                simulator.state = "releasing"  # the watcher leaves it alone while the result is taken
        if releasing:  # asked twice: the first release is taking the result, and this one waits for it
            simulator.gone.wait()
        else:
            error = None
            if was_up and simulator.launch.get("on_release"):
                try:
                    simulator.result = self._result(simulator)
                except Exception as failure:  # the caller still gets the memory freed and learns why there is none
                    error = f"no result: {failure}"
            self._end(simulator, "released", error)
            simulator.gone.wait(timeout=30)
        return {**simulator.view(self.host), "result": simulator.result}

    def held(self) -> dict[str, tuple[int, int | None]]:
        """Map simulator IDs to GPU and requested memory until cleanup finishes."""
        with self._lock:
            return {one.id: (one.gpu, one.gpu_memory_mib) for one in self._simulators.values() if not one.gone.is_set()}

    def held_cpu_memory_mib(self) -> dict[str, int]:
        """Map the held simulators that declared CPU memory to that amount in MiB."""
        with self._lock:
            return {
                one.id: one.cpu_memory_mib
                for one in self._simulators.values()
                if not one.gone.is_set() and one.cpu_memory_mib is not None
            }

    def simulator(self, simulator_id: str) -> PooledSimulator:
        """Return the worker's simulator record or raise `KeyError` for an unknown or purged ID."""
        with self._lock:
            return self._simulators[simulator_id]

    def readings(self) -> dict:
        """Report GPU usage, CPU memory in use, and average CPU cores used since the last call.

        Also how many simulators start at once here and which still take one of those starts: the pool gives no
        more than that. A failed or released start counts until what it left is stopped, when the next one begins.
        """
        now, moment = cpu_seconds(), time.monotonic()
        with self._lock:
            before, at = self._cpu
            self._cpu = (now, moment)
            starting = [one.id for one in self._simulators.values() if one.takes_start_slot]
        used = None if before is None or now is None or moment <= at else round((now - before) / (moment - at), 1)
        return {
            "gpus": gpu_readings(self.gpus),
            "cpus_used": used,
            "cpus": cpus(),
            "cpu_memory_used_mib": cpu_memory_used_mib(),
            "start_slots": self.starts_at_once,
            "starting": starting,
        }

    def status(self) -> dict:
        """Return the simulators held on each GPU."""
        with self._lock:
            held = [one for one in self._simulators.values() if not one.gone.is_set()]
        gpus = [
            {"gpu": gpu, "total_mib": total, "simulators": [one.view(self.host) for one in held if one.gpu == gpu]}
            for gpu, total in self.total_mib.items()
        ]
        return {
            "host": self.host,
            "worker_group": self.worker_group,
            "gpus": gpus,
            "cpu_memory_mib": self.cpu_memory_mib,
        }

    def close(self) -> None:
        """Reject new starts and shut down simulators in parallel."""
        with self._lock:
            self._closed.set()
            pending = [sim for sim in self._simulators.values() if not sim.gone.is_set()]
        if not pending:
            return

        def shutdown(simulator: PooledSimulator) -> None:
            self._end(simulator, "expired", "the worker closed")
            # Startup or a concurrent release may already own cleanup.
            simulator.gone.wait(timeout=30)

        # Overlap SIGTERM grace periods so they don't add up past the launcher's shutdown timeout.
        with ThreadPoolExecutor(max_workers=len(pending), thread_name_prefix="worker-stop") as executor:
            list(executor.map(shutdown, pending))

    def _directory(self, simulator_id: str, attempt: int) -> Path:
        return self.root / (simulator_id if attempt == 1 else f"{simulator_id}-{attempt}")

    def _fill(self, text: str, simulator: PooledSimulator) -> str:
        """Expand simulator placeholders in a command argument or URL."""
        values = {"port": simulator.port, "gpu": simulator.gpu, "directory": simulator.directory, "id": simulator.id}
        for name, value in values.items():  # not str.format: a command may hold braces of its own
            text = text.replace("{" + name + "}", str(value))
        return text

    def _environment(self, simulator: PooledSimulator) -> dict[str, str]:
        return {
            **{name: value for name, value in os.environ.items() if name != "SIMULATOR_POOL_TOKEN"},
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # number GPUs as nvidia-smi does, whose indices the pool places by
            # A worker whose GPUs are hidden has one place, for simulators that need no GPU: they stay hidden.
            "CUDA_VISIBLE_DEVICES": "" if gpus_hidden() else str(simulator.gpu),
            "SIMULATOR_GPU": str(simulator.gpu),
            "SIMULATOR_PORT": str(simulator.port),
            "SIMULATOR_DIRECTORY": str(simulator.directory),
            "SIMULATOR_ID": simulator.id,
        }

    def _launch(self, simulator: PooledSimulator, attempt: int) -> bool:
        """Attempt startup once. Return `False` if cancelled during startup."""
        directory = self._directory(simulator.id, attempt)
        directory.mkdir(parents=True)
        simulator.directory = directory
        if simulator.launch.get("files"):
            unpack(simulator.launch["files"], directory)
        with open(directory / "simulator.log", "wb") as log:
            simulator.process = subprocess.Popen(
                [self._fill(word, simulator) for word in simulator.launch["command"]],
                cwd=directory,
                env=self._environment(simulator),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # its own process group, so stopping it stops what it started
            )
        if not simulator.launch.get("ready"):  # nothing to wait for: it is the caller's as soon as it runs
            return simulator.state == "starting"
        url = self._fill(simulator.launch["ready"], simulator)
        deadline = time.monotonic() + self.start_timeout
        while not answers(url):
            if simulator.state != "starting":  # released meanwhile
                return False
            if (code := exit_code(simulator.process)) is not None:
                raise RuntimeError(f"the command exited with {code} before {url} answered; {last_lines(directory)}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"{url} did not answer within {self.start_timeout:.0f} s; {last_lines(directory)}")
            time.sleep(self.poll)
        return True

    def _start(self, simulator: PooledSimulator) -> None:
        """Retry failed launches within the concurrency limit and publish the address when ready."""
        if self._turn is not None:
            self._turn.acquire()
        began = time.monotonic()
        up = False
        try:
            if simulator.state != "starting":  # released while it waited its turn
                return
            for attempt in range(1, self.start_attempts + 1):
                try:
                    if not self._launch(simulator, attempt):
                        return
                    break
                except Exception as failure:  # one bad start is not its end: what it left is stopped, and once more
                    if attempt == self.start_attempts or simulator.state != "starting":
                        raise
                    say(f"simulator {simulator.id} did not start ({failure}); starting it again")
                    if simulator.process is not None:  # none if the start failed before it made one
                        stop(simulator.process)
                        simulator.process = None
            with self._lock:
                if simulator.state == "starting":
                    up = True
                    simulator.takes_start_slot = False  # up: its turn is given back right below
                    simulator.state, simulator.address = "ready", f"http://{self.host}:{simulator.port}"
                    simulator.expires = time.monotonic() + self.release_timeout
                    simulator.start_s = round(time.monotonic() - began, 1)
                    say(f"simulator {simulator.id} up on GPU {simulator.gpu}, port {simulator.port}, after {time.monotonic() - simulator.asked:.0f} s ({time.monotonic() - began:.0f} s to start)")  # fmt: skip
        except Exception as failure:
            self._end(simulator, "failed", str(failure))
        finally:
            if not up:  # failed, or ended while it started: only now is nothing of it left on its GPU
                self._cleanup(simulator)
            if self._turn is not None:
                self._turn.release()
            with self._lock:
                simulator.takes_start_slot = False  # failed or released: only now can the next one start here

    def _result(self, simulator: PooledSimulator) -> object:
        """Parse the `on_release` command's stdout as JSON or keep its last 4,000 characters under `output`."""
        # Shutdown must either prevent the launch or see the process before it starts cleanup.
        with self._lock:
            if self._closed.is_set() or simulator.state != "releasing":
                return None
            process = simulator.result_process = subprocess.Popen(
                [self._fill(word, simulator) for word in simulator.launch["on_release"]],
                cwd=simulator.directory,
                env=self._environment(simulator),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        with process:
            try:
                stdout, stderr = process.communicate(
                    timeout=simulator.launch.get("on_release_timeout") or RESULT_TIMEOUT
                )
            except subprocess.TimeoutExpired as late:
                raise RuntimeError(f"the on_release command took more than {late.timeout:.0f} s") from None
            finally:  # communicate() records the exit, so a later stop() skips the group: end what is left of it here
                _kill_group(process.pid)
        if process.returncode != 0:
            raise RuntimeError(f"the on_release command exited with {process.returncode}: {(stderr or stdout)[-400:]}")
        try:
            return json.loads(stdout)
        except ValueError:
            return {"output": stdout[-4000:]}

    def _end(
        self, simulator: PooledSimulator, state: str, error: str | None = None, *, only_from: tuple[str, ...] = OPEN
    ) -> None:
        """Set the final state only if the current state is in `only_from`.

        Check and update the state under one lock so only one caller ends the simulator.
        During startup, the launch thread owns cleanup because it may still be creating the process.
        """
        with self._lock:
            if simulator.state not in only_from:
                return
            was = simulator.state
            simulator.state, simulator.error = state, error or simulator.error
        say(f"simulator {simulator.id} {state} after {time.monotonic() - simulator.asked:.0f} s" + (f": {simulator.error}" if simulator.error else "")
            + (f"; result {json.dumps(simulator.result)[:700]}" if simulator.result is not None else ""))  # fmt: skip
        if was != "starting":
            self._cleanup(simulator)

    def _cleanup(self, simulator: PooledSimulator) -> None:
        """Stop both process groups before freeing the simulator's GPU reservation."""
        if simulator.result_process is not None:
            stop(simulator.result_process)
            simulator.result_process = None
        if simulator.process is not None:
            stop(simulator.process)
        simulator.launch = {}  # it may carry files; nothing starts from it any more
        simulator.ended = time.monotonic()
        simulator.gone.set()

    def _watch(self) -> None:
        """Record process exits, expire reservations, and purge old records."""
        while not self._closed.wait(self.poll):
            with self._lock:
                held = [one for one in self._simulators.values() if one.state in ("ready", "exited")]
                for one in held:
                    if one.state == "ready" and one.process is not None and exit_code(one.process) is not None:
                        # its command ended by itself: the caller learns how, and it stays theirs until released
                        one.state, one.exit_code = "exited", one.process.returncode
                        say(f"simulator {one.id} exited with {one.exit_code}; held until it is released")
                old = time.monotonic() - self.keep_ended
                purged = [one for one in self._simulators.values() if one.ended is not None and one.ended < old]
                for one in purged:
                    del self._simulators[one.id]
            for one in purged:  # their files go with their records, or a long run fills the disk
                for attempt in range(1, self.start_attempts + 1):
                    shutil.rmtree(self._directory(one.id, attempt), ignore_errors=True)
            for simulator in held:
                if simulator.expires is not None and time.monotonic() > simulator.expires:
                    self._end(
                        simulator,
                        "expired",
                        f"not released within {self.release_timeout:.0f} s",
                        only_from=("ready", "exited"),
                    )


def answers(url: str) -> bool:
    """Return whether `url` answers a GET with a 2xx status."""
    try:
        with urllib.request.urlopen(url, timeout=5) as answer:
            return 200 <= answer.status < 300
    except (OSError, ValueError):  # refused, timed out, an HTTP error status, or not a URL
        return False


def free(port: int) -> bool:
    """Return whether `port` can be bound now. The check does not reserve it."""
    with socket.socket() as test:
        try:
            test.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def last_lines(directory: Path) -> str:
    """Summarize the last three nonempty lines of the most recently updated nonempty log."""
    logs = [file for file in directory.rglob("*.log") if file.is_file() and file.stat().st_size]
    if not logs:
        return "it wrote no log"
    log = max(logs, key=lambda file: file.stat().st_mtime)
    lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
    return f"{log.name} ends: " + " | ".join(lines[-3:])[-400:]


def exit_code(process: subprocess.Popen) -> int | None:
    """Return the exit code, or `None` while the process runs.

    Stop remaining processes only on first observing the exit. The OS may reuse the group ID later.
    """
    if process.returncode is not None:
        return process.returncode
    code = process.poll()
    if code is not None:
        _kill_group(process.pid)
    return code


def _kill_group(group: int) -> None:
    try:
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):  # nothing of the group is left
        pass


def _group_runs(group: int) -> bool:
    """Return whether a process of the group still runs. One that exited but was not reaped holds no GPU memory."""
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        return False
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _, process_group = stat.read_text().rsplit(")", 1)[1].split()[:3]
        except (OSError, IndexError, ValueError):  # it ended meanwhile
            continue
        if int(process_group) == group and state not in ("Z", "X"):
            return True
    return False  # only unreaped processes are left, or this system has no /proc to tell them apart


def stop(process: subprocess.Popen, grace: float = 10) -> None:
    """Send SIGTERM to the process group, then SIGKILL to any remaining processes, and wait until none runs."""
    if exit_code(process) is not None:  # it ended by itself, and what it left was stopped when that was seen
        return
    for signal_number in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, signal_number)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            continue
        break
    _kill_group(process.pid)  # the leader went; what is left of its group gets no more time
    # A killed process keeps its GPU memory until it has exited, and the caller frees the reservation next.
    deadline = time.monotonic() + grace
    while _group_runs(process.pid) and time.monotonic() < deadline:
        time.sleep(0.05)


def gpus_hidden() -> bool:
    """Return whether `CUDA_VISIBLE_DEVICES` is set and names no GPU, which hides every GPU from CUDA."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible is not None and not visible.replace(",", " ").split()


def local_gpus() -> list[int]:
    """Resolve GPU indices from `CUDA_VISIBLE_DEVICES` or, if unset, from `nvidia-smi`.

    Accept numeric indices and UUID prefixes. Return `[0]`, one place for CPU-only simulators, on a
    machine without GPUs and when `CUDA_VISIBLE_DEVICES` hides them. Raise `RuntimeError` for a name
    that is not exactly one GPU `nvidia-smi` lists: any other GPU would be one this worker was not given.
    """
    if gpus_hidden():
        return [0]
    query = ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]
    try:
        listed = subprocess.run(query, capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        listed = []
    index_of = {uuid.strip(): int(index) for index, uuid in (line.split(",") for line in listed if line.strip())}
    allowed = [name.strip() for name in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if name.strip()]
    if not allowed:
        return sorted(index_of.values()) or [0]
    gpus: list[int] = []
    for name in allowed:
        # A UUID may be shortened to its start, as CUDA allows.
        found = [int(name)] if name.isdigit() else [index for uuid, index in index_of.items() if uuid.startswith(name)]
        if not found:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES names {name!r}, which nvidia-smi does not list")
        if len(found) > 1:  # CUDA refuses such a name too
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES names {name!r}, which is the start of {len(found)} GPUs' UUIDs")
        gpus += found
    return gpus


def _nvidia_smi(fields: str) -> list[list[int]]:
    """Query integer fields from `nvidia-smi`, skipping GPUs with unavailable values and all that are hidden."""
    if gpus_hidden():
        return []
    query = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    try:
        lines = subprocess.run(query, capture_output=True, text=True, check=True, timeout=30).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in lines:
        try:
            rows.append([int(part) for part in line.split(",")])
        except ValueError:  # some devices report N/A
            continue
    return rows


def gpu_total_mib() -> dict[int, int]:
    """Return GPU capacities in MiB, or an empty dict if `nvidia-smi` is unavailable."""
    return {gpu: total for gpu, total in _nvidia_smi("index,memory.total") if total > 0}


def gpu_readings(gpus: list[int]) -> dict[int, dict[str, int]]:
    """Return memory usage (MiB) and utilization (%) per GPU."""
    return {
        gpu: {"used_mib": used, "busy_percent": busy}
        for gpu, used, busy in _nvidia_smi("index,memory.used,utilization.gpu")
        if gpu in gpus
    }


def address_toward(url: str) -> str:
    """Return the local IPv4 address used to reach `url`."""
    target = urllib.parse.urlparse(url)
    if target.hostname is None:
        raise ValueError(f"no host in {url!r}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((socket.gethostbyname(target.hostname), target.port or 80))  # a UDP connect sends nothing
        return probe.getsockname()[0]


def free_port(preferred: int, tries: int = 500) -> int:
    """Return `preferred` if it is free, else a free port picked at random. The check does not reserve it."""
    for port in [preferred, *(random.randrange(20000, 30000) for _ in range(tries))]:
        if free(port):
            return port
    raise RuntimeError(f"no free port after {tries} tries")


def cpu_seconds(file: Path = Path("/sys/fs/cgroup/cpu.stat")) -> float | None:
    """Return cumulative CPU seconds for this container, or `None` if unavailable."""
    try:
        return (
            next(int(line.split()[1]) for line in file.read_text().splitlines() if line.startswith("usage_usec")) / 1e6
        )
    except (OSError, StopIteration, ValueError):
        return None


def cpus(file: Path = Path("/sys/fs/cgroup/cpu.max")) -> float:
    """Return the container's CPU quota in cores, falling back to the host CPU count."""
    try:
        quota, period = file.read_text().split()
        return int(quota) / int(period)
    except (OSError, ValueError):  # no limit ("max") or no such file
        return float(os.cpu_count() or 0)


def cgroup_directory(mounts: str, path: str, v2: bool) -> tuple[Path, Path] | None:
    """Return where the mountinfo text `mounts` shows the cgroup `path`: (the mount's directory, the cgroup's).

    A mount shows the part of the hierarchy below its root: with root `/job`, the cgroup `/job/worker` is the
    mount's directory `worker`. Among several mounts, the one with the deepest root. `None`: no mount shows it.
    """
    found: tuple[int, Path, Path] | None = None
    for line in mounts.splitlines():
        before, separator, after = line.partition(" - ")
        mount, filesystem = before.split(), after.split()
        if not separator or len(mount) < 5 or len(filesystem) < 3:
            continue
        if filesystem[0] != ("cgroup2" if v2 else "cgroup") or not (v2 or "memory" in filesystem[2].split(",")):
            continue
        top, point = (re.sub(r"\\([0-7]{3})", lambda code: chr(int(code.group(1), 8)), name) for name in mount[3:5])
        try:
            below = PurePosixPath(path).relative_to(top)
        except ValueError:  # the cgroup is outside what this mount shows
            continue
        depth = len(PurePosixPath(top).parts)
        if found is None or depth > found[0]:
            found = (depth, Path(point), Path(point) / below)
    return None if found is None else found[1:]


def memory_cgroup(
    process: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup"), mounts: Path | None = None
) -> tuple[Path, int | None]:
    """Return the cgroup that limits this process's CPU memory and its limit in bytes (`None`: no limit).

    `mounts` (default: `mountinfo` next to `process`) says where the process's cgroup is in the file system;
    unreadable, it is taken to be `root` plus the cgroup's path. In a container the process's cgroup is the top
    directory itself, also when its path names a cgroup of the host that the container cannot see. Under a
    systemd service or a Slurm job it is below the top, and the limit can sit on any cgroup on the way up: the
    smallest one binds. Reads cgroup v2, then the v1 memory controller; without a limit, returns the process's
    own cgroup.
    """
    v2 = v1 = None
    try:
        for line in process.read_text().splitlines():
            hierarchy, controllers, path = line.split(":", 2)
            if hierarchy == "0" and not controllers:
                v2 = path
            elif "memory" in controllers.split(","):
                v1 = path
    except (OSError, ValueError):
        pass
    if v2 is None and v1 is None:
        v2 = "/"
    try:
        mountinfo = (process.parent / "mountinfo" if mounts is None else mounts).read_text()
    except OSError:
        mountinfo = ""
    for path, unified, top, limit_file, usage_file in (
        (v2, True, root, "memory.max", "memory.current"),
        (v1, False, root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ):
        if path is None:
            continue
        top, own = cgroup_directory(mountinfo, path, unified) or (top, top / path.lstrip("/"))
        if not own.is_dir():  # a host path seen from inside a container: the container's cgroup is mounted at the top
            own = top
        found: tuple[Path, int | None] = (own, None)
        for directory in (own, *own.parents):
            try:
                limit = int((directory / limit_file).read_text())
            except (OSError, ValueError):  # no limit ("max") or no such file
                limit = None
            if limit is not None and limit < 2**60 and (found[1] is None or limit < found[1]):  # v1: huge = no limit
                found = (directory, limit)
            if directory == top:
                break
        if found[1] is not None or (own / usage_file).exists():
            return found
    return root, None


def cpu_memory_limit_mib(
    process: Path = Path("/proc/self/cgroup"),
    root: Path = Path("/sys/fs/cgroup"),
    machine: Path = Path("/proc/meminfo"),
) -> int | None:
    """Return the CPU memory this worker may use in MiB; `None` if unreadable.

    The smaller of its cgroup's limit and the machine's memory: a limit can be set above what the machine has.
    """
    limit = memory_cgroup(process, root)[1]
    try:
        line = next(line for line in machine.read_text().splitlines() if line.startswith("MemTotal:"))
        total = int(line.split()[1]) // 1024
    except (OSError, StopIteration, ValueError, IndexError):
        total = None
    amounts = [amount for amount in (None if limit is None else limit // 2**20, total) if amount is not None]
    return min(amounts) if amounts else None


def cpu_memory_used_mib(process: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """Return the CPU memory in use in MiB in the cgroup that limits this worker, without file cache the kernel can drop."""
    directory = memory_cgroup(process, root)[0]
    for usage_file, inactive in (("memory.current", "inactive_file"), ("memory.usage_in_bytes", "total_inactive_file")):
        try:
            used = int((directory / usage_file).read_text())
            stat = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
            return max(0, used - int(stat.get(inactive, 0))) // 2**20
        except (OSError, ValueError):
            continue
    return None

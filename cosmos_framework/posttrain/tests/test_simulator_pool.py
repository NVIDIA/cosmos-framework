# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The pool and its workers with a stand-in simulator: a small HTTP server. No GPU."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pytest

from cosmos_framework.posttrain.simulator_pool import client, transport
from cosmos_framework.posttrain.simulator_pool import worker as worker_module
from cosmos_framework.posttrain.simulator_pool.pool import Pool
from cosmos_framework.posttrain.simulator_pool.worker import Worker
from cosmos_framework.posttrain.tests.helpers.simulator_pool import fake_nvidia_smi, free_ports

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# The stand-in: answers GET with what the worker gave it (GPU, port, directory, ID) and the words after its port.
STAND_IN = """
import http.server, json, os, sys
port = int(sys.argv[1])
own = {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "port": os.environ["SIMULATOR_PORT"], "id": os.environ["SIMULATOR_ID"],
       "directory": os.environ["SIMULATOR_DIRECTORY"], "cwd": os.getcwd(), "words": sys.argv[2:]}
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        own.setdefault("first_path", self.path)
        body = json.dumps(own).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *args): pass
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""
SERVE = [sys.executable, "-c", STAND_IN, "{port}"]  # a simulator that listens on its port
READY = "http://127.0.0.1:{port}/"
SLEEP = ["sleep", "300"]  # a simulator that only runs
RESULT = [sys.executable, "-c", "import json, os; print(json.dumps({'gpu': int(os.environ['SIMULATOR_GPU'])}))"]

REPOSITORY = Path(__file__).resolve().parents[3]
MODULE = "cosmos_framework.posttrain.simulator_pool"
GPU = 96000  # MiB of the stand-in GPUs


def until(condition: Callable[[], object], seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true in time"
        time.sleep(0.02)


def get(address: str) -> dict:
    with urllib.request.urlopen(address, timeout=5) as answer:
        return json.loads(answer.read())


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


# ---- the pool alone: which GPU a request gets. The workers are stand-ins that start nothing. ----


class Stub:
    """A worker that only notes what it was asked to start."""

    def __init__(self) -> None:
        self.views: dict[str, dict] = {}
        self.started: list[tuple[str, int, int | None, dict]] = []
        self.memory: dict[str, int | None] = {}  # the CPU memory each start came with
        self.release_waits: list[float | None] = []
        self.refuse: Exception | None = None
        self.state = "ready"  # the state a simulator is in when its start returns

    def start(
        self, simulator_id: str, gpu: int, gpu_memory_mib: int | None, launch: dict, cpu_memory_mib: int | None = None
    ) -> dict:
        if self.refuse is not None:
            raise self.refuse
        self.started.append((simulator_id, gpu, gpu_memory_mib, launch))
        self.memory[simulator_id] = cpu_memory_mib
        self.views[simulator_id] = {"id": simulator_id, "state": self.state, "address": "http://stub", "gpu": gpu, "held": True}  # fmt: skip
        return self.views[simulator_id]

    def view(self, simulator_id: str) -> dict:
        return self.views[simulator_id]

    def release(self, simulator_id: str, timeout: float | None = None) -> dict:
        self.release_waits.append(timeout)
        return {**self.views.pop(simulator_id), "state": "released", "held": False, "result": {"stub": True}}

    def held(self) -> dict[str, tuple[int, int | None]]:
        return {simulator_id: (gpu, mib) for simulator_id, gpu, mib, _ in self.started if simulator_id in self.views}


def machine(
    pool: Pool, name: str, gpus: int = 1, *, total: int | None = GPU, group: str = "", memory: int | None = None
) -> Stub:
    stub = Stub()
    pool.register(name, stub, dict.fromkeys(range(gpus), total), worker_group=group, cpu_memory_mib=memory)
    return stub


def ask(pool: Pool, mib: int | None = None, group: str = "", memory: int | None = None) -> str:
    request = {"command": ["simulator"], "gpu_memory_mib": mib, "worker_group": group, "cpu_memory_mib": memory}
    return pool.acquire({key: value for key, value in request.items() if value})["id"]


def place(pool: Pool, simulator_id: str) -> tuple[str, int]:
    """Return the worker and GPU a request was placed on, once it was."""
    until(lambda: pool.simulator(simulator_id)["state"] != "waiting")
    view = pool.simulator(simulator_id)
    return view["worker"], view["gpu"]


def waits(pool: Pool, simulator_id: str) -> bool:
    time.sleep(0.2)  # long enough for the pool to have placed it if it could
    return pool.simulator(simulator_id)["state"] == "waiting"


def test_simulators_share_a_gpu_until_the_memory_they_declared_reaches_its_total() -> None:
    pool = Pool()
    stub = machine(pool, "a")
    nine = [ask(pool, 10000) for _ in range(9)]
    assert {place(pool, one) for one in nine} == {("w1", 0)}
    tenth = ask(pool, 10000)  # 100000 MiB declared would be more than the GPU's 96000
    assert waits(pool, tenth)
    assert pool.status()["workers"][0]["gpus"][0] | {"used_mib": 0, "busy_percent": 0} == {
        "gpu": 0, "simulators": 9, "declared_mib": 90000, "whole": False, "total_mib": GPU, "used_mib": 0, "busy_percent": 0,
    }  # fmt: skip
    assert pool.status()["waiting"] == 1
    assert pool.release(nine[0])["result"] == {"stub": True}
    assert place(pool, tenth) == ("w1", 0)
    assert [mib for _, _, mib, _ in stub.started] == [10000] * 10


def test_simulators_of_different_sizes_share_a_gpu() -> None:
    pool = Pool()
    machine(pool, "a")
    large, small = ask(pool, 70000), ask(pool, 20000)
    assert place(pool, large) == place(pool, small) == ("w1", 0)
    another = ask(pool, 20000)  # 110000 > 96000
    assert waits(pool, another)
    pool.release(small)
    assert place(pool, another) == ("w1", 0)


def test_a_request_that_declares_no_memory_gets_a_gpu_to_itself() -> None:
    pool = Pool()
    machine(pool, "a", gpus=2)
    whole = ask(pool)
    assert place(pool, whole) == ("w1", 0)
    small = ask(pool, 1000)
    assert place(pool, small) == ("w1", 1)  # nothing joins the simulator that has GPU 0 whole
    second = ask(pool)
    assert waits(pool, second)  # and a whole GPU is an empty one
    assert pool.status()["workers"][0]["gpus"][0] | {"used_mib": 0, "busy_percent": 0} == {
        "gpu": 0, "simulators": 1, "declared_mib": 0, "whole": True, "total_mib": GPU, "used_mib": 0, "busy_percent": 0,
    }  # fmt: skip
    pool.release(small)
    assert place(pool, second) == ("w1", 1)


def test_requests_go_to_the_emptiest_gpu_so_few_simulators_get_a_gpu_each() -> None:
    pool = Pool()
    machine(pool, "a", gpus=2)
    machine(pool, "b", gpus=2)
    first = [place(pool, ask(pool, 10000)) for _ in range(4)]
    assert sorted(first) == [("w1", 0), ("w1", 1), ("w2", 0), ("w2", 1)]  # one each before any GPU has two
    assert first[:2] == [("w1", 0), ("w2", 0)]  # and between equal GPUs, the machine with fewer simulators
    second = [place(pool, ask(pool, 10000)) for _ in range(4)]
    assert sorted(second) == sorted(first)  # then two each
    pool2 = Pool()
    machine(pool2, "a", gpus=2)
    assert place(pool2, ask(pool2, 50000)) == ("w1", 0)
    assert place(pool2, ask(pool2, 10000)) == ("w1", 1)
    assert place(pool2, ask(pool2, 10000)) == ("w1", 1)  # 10 % declared is emptier than 50 %
    assert place(pool2, ask(pool2, 40000)) == ("w1", 1)  # 21 % too
    assert place(pool2, ask(pool2, 10000)) == ("w1", 0)  # now GPU 1 has 62 %


def test_gpu_selection_compares_reserved_fractions_across_different_capacities() -> None:
    pool = Pool()
    machine(pool, "small", total=20000)
    machine(pool, "large", total=80000)
    assert place(pool, ask(pool, 10000)) == ("w1", 0)
    assert place(pool, ask(pool, 20000)) == ("w2", 0)
    # Both GPUs fit the request. The larger GPU has more MiB reserved but a lower load (25% vs 50%).
    assert place(pool, ask(pool, 1000)) == ("w2", 0)


def test_a_request_that_does_not_fit_holds_back_the_later_ones_of_its_group_only() -> None:
    pool = Pool()
    machine(pool, "a", group="x")
    machine(pool, "b", group="y")
    first = ask(pool, 60000, group="x")
    assert place(pool, first) == ("w1", 0)
    large, small = ask(pool, 60000, group="x"), ask(pool, 1000, group="x")
    assert waits(pool, large) and waits(pool, small)  # the small one would fit, and waits its turn
    assert place(pool, ask(pool, 1000, group="y")) == ("w2", 0)  # another group's queue is its own
    pool.release(first)
    assert place(pool, large) == place(pool, small) == ("w1", 0)


def test_a_request_larger_than_every_gpu_of_its_group_fails_and_holds_nothing_back() -> None:
    pool = Pool()
    machine(pool, "a")
    too_large, small = ask(pool, GPU + 1), ask(pool, 1000)
    until(lambda: pool.simulator(too_large)["state"] == "failed")
    assert "more than any GPU of its worker group has (96000 MiB)" in pool.simulator(too_large)["error"]
    assert place(pool, small) == ("w1", 0)
    assert pool.release(too_large)["state"] == "failed"
    early = ask(Pool(), GPU + 1)  # no worker has joined: nothing says yet that it cannot fit
    assert early


def test_a_gpu_whose_memory_is_unknown_takes_only_a_simulator_that_wants_it_whole() -> None:
    pool = Pool()
    machine(pool, "a", total=None)
    sized = ask(pool, 1000)
    until(lambda: pool.simulator(sized)["state"] == "failed")
    assert "no GPU of its worker group reports its memory" in pool.simulator(sized)["error"]
    assert place(pool, ask(pool)) == ("w1", 0)


def test_a_worker_gets_only_the_requests_of_its_group() -> None:
    pool = Pool()
    machine(pool, "a", group="robodojo")
    other = ask(pool, 1000, group="robolab")
    assert waits(pool, other)
    assert place(pool, ask(pool, 1000, group="robodojo")) == ("w1", 0)
    machine(pool, "b", group="robolab")
    assert place(pool, other) == ("w2", 0)


@pytest.mark.parametrize(
    "request_",
    [
        {},
        {"command": "python sim.py"},
        {"command": []},
        {"command": ["sim", 1]},
        {"command": ["sim"], "gpu_memory_mib": 0},
        {"command": ["sim"], "gpu_memory_mib": -5},
        {"command": ["sim"], "gpu_memory_mib": 9.5},
        {"command": ["sim"], "gpu_memory_mib": "9210"},
        {"command": ["sim"], "gpu_memory_mib": True},
        {"command": ["sim"], "gpu_memory_gb": 9},
        {"command": ["sim"], "cpu_memory_mib": 0},
        {"command": ["sim"], "cpu_memory_mib": 12.5},
        {"command": ["sim"], "cpu_memory_mib": "12000"},
        {"command": ["sim"], "cpu_memory_mib": True},
        {"command": ["sim"], "on_release": "grade"},
        {"command": ["sim"], "on_release_timeout": 0},
        {"command": ["sim"], "on_release_timeout": "600"},
        {"command": ["sim"], "on_release_timeout": True},
        {"command": ["sim"], "ready": 8100},
        {"command": ["sim"], "worker_group": 3},
    ],
)
def test_a_request_the_pool_cannot_read_is_refused(request_: dict) -> None:
    with pytest.raises(ValueError):
        Pool().acquire(request_)


def test_the_pool_passes_the_launch_fields_on_and_keeps_its_own() -> None:
    pool = Pool()
    stub = machine(pool, "a", group="x")
    request = {"command": ["sim", "--port", "{port}"], "ready": READY, "on_release": ["grade"], "files": "abc"}
    place(pool, pool.acquire({**request, "gpu_memory_mib": 9210, "worker_group": "x"})["id"])
    assert stub.started[0][1:] == (0, 9210, request)


def test_the_pool_waits_for_a_release_as_long_as_the_request_allows_its_on_release() -> None:
    pool = Pool()
    stub = machine(pool, "a")
    request = {"command": ["sim"], "on_release": ["grade"], "gpu_memory_mib": 1000}
    usual = pool.acquire(request)["id"]
    longer = pool.acquire({**request, "on_release_timeout": 3600})["id"]
    place(pool, usual), place(pool, longer)
    assert stub.started[1][3]["on_release_timeout"] == 3600  # the worker is told too
    pool.release(usual), pool.release(longer)
    assert stub.release_waits == [client.RESULT_TIMEOUT + client.MARGIN, 3600 + client.MARGIN]


def test_a_waiting_request_can_be_released_and_a_release_can_be_repeated() -> None:
    pool = Pool()
    waiting = ask(pool, 1000)  # no worker yet
    assert pool.release(waiting) == {**pool.simulator(waiting), "result": None}
    assert pool.simulator(waiting)["state"] == "released"
    machine(pool, "a")
    placed = ask(pool, 1000)
    place(pool, placed)
    assert pool.release(placed) == pool.release(placed)
    assert pool.status()["workers"][0]["gpus"][0]["simulators"] == 0
    with pytest.raises(KeyError):
        pool.simulator("no-such-id")


@pytest.mark.parametrize("outcome", ["accepted", "refused", "lost_reply"])
def test_release_during_dispatch_clears_the_reservation_without_retrying(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    pool = Pool()
    stub = machine(pool, "a")
    start = stub.start
    dispatching = threading.Event()
    resume = threading.Event()

    def delayed_start(simulator_id: str, gpu: int, gpu_memory_mib: int | None, launch: dict, cpu_memory_mib: int | None = None) -> dict:  # fmt: skip
        dispatching.set()
        assert resume.wait(timeout=5)
        view = start(simulator_id, gpu, gpu_memory_mib, launch)
        if outcome == "lost_reply":
            raise TimeoutError("lost start reply")
        return view

    monkeypatch.setattr(stub, "start", delayed_start)
    if outcome == "refused":
        stub.refuse = ValueError("start refused")
    simulator_id = ask(pool, 1000)
    try:
        assert dispatching.wait(timeout=5)
        assert pool.release(simulator_id)["state"] == "released"
    finally:
        resume.set()
    until(lambda: pool.status()["workers"][0]["gpus"][0]["simulators"] == 0)
    assert pool.status()["waiting"] == 0
    assert not stub.views
    assert pool.release(simulator_id)["state"] == "released"


def test_the_workers_report_corrects_the_pools_table() -> None:
    pool = Pool(settle=0)
    stub = machine(pool, "a")
    lost = ask(pool, 60000)
    place(pool, lost)
    stub.views.pop(lost)  # the worker lost it: say, it was restarted
    waiting = ask(pool, 60000)
    assert waits(pool, waiting)
    pool.register("a", stub, {0: GPU}, held={"of-another-pool": (0, 50000)})
    assert waits(pool, waiting)  # the memory of the lost one is free, but what the worker holds counts
    assert pool.status()["workers"][0]["gpus"][0]["declared_mib"] == 50000
    pool.register("a", stub, {0: GPU}, held={})
    assert place(pool, waiting) == ("w1", 0)
    assert pool.simulator(lost)["state"] == "failed"


def test_a_report_made_before_a_simulator_reached_its_worker_does_not_free_its_memory() -> None:
    pool = Pool(settle=60)
    stub = machine(pool, "a")
    placed = ask(pool, 60000)
    place(pool, placed)
    pool.register("a", stub, {0: GPU}, held={})  # as the worker saw itself a moment before the start
    assert waits(pool, ask(pool, 60000))


def test_a_worker_that_refuses_a_start_gets_no_more_until_it_registers_again() -> None:
    pool = Pool()
    stub = machine(pool, "a")
    stub.refuse = ValueError("GPU 0 has 10 MiB undeclared")
    refused = ask(pool, 1000)
    assert waits(pool, refused)
    stub.refuse = None
    assert waits(pool, refused)  # the pool does not ask it again by itself
    pool.register("a", stub, {0: GPU}, held={})
    assert place(pool, refused) == ("w1", 0)


def test_lost_start_reply_keeps_the_request_on_its_original_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Pool()
    first = machine(pool, "a")
    second = machine(pool, "b")
    start = first.start

    def lose_reply(simulator_id: str, gpu: int, gpu_memory_mib: int | None, launch: dict, cpu_memory_mib: int | None = None) -> dict:  # fmt: skip
        start(simulator_id, gpu, gpu_memory_mib, launch)
        raise TimeoutError("lost start reply")

    monkeypatch.setattr(first, "start", lose_reply)
    simulator_id = ask(pool, 1000)
    assert place(pool, simulator_id) == ("w1", 0)
    assert first.held() == {simulator_id: (0, 1000)}
    assert not second.started
    assert pool.status()["workers"][0]["gpus"][0]["declared_mib"] == 1000
    assert pool.release(simulator_id)["state"] == "released"
    assert not first.held()


@pytest.mark.parametrize("retry", ["caller", "registration"])
def test_failed_release_keeps_the_reservation_until_retry(monkeypatch: pytest.MonkeyPatch, retry: str) -> None:
    pool = Pool()
    stub = machine(pool, "a")
    simulator_id = ask(pool)
    assert place(pool, simulator_id) == ("w1", 0)

    def unreachable(simulator_id: str, timeout: float | None = None) -> dict:
        raise ConnectionRefusedError("worker offline")

    with monkeypatch.context() as patch:
        patch.setattr(stub, "release", unreachable)
        assert pool.release(simulator_id)["state"] == "failed"
    assert pool.status()["workers"][0]["gpus"][0]["whole"]
    if retry == "registration":
        pool.register("a", stub, {0: GPU}, held=stub.held())
        until(lambda: not stub.held(), seconds=2)
    released = pool.release(simulator_id)
    assert released["state"] == "released" and released["result"] == {"stub": True}
    assert pool.release(simulator_id) == released
    assert pool.status()["workers"][0]["gpus"][0]["simulators"] == 0


def test_a_worker_not_heard_from_gets_no_requests() -> None:
    pool = Pool(forget_after=0.3)
    stub = machine(pool, "a")
    time.sleep(0.4)
    silent = ask(pool, 1000)
    assert waits(pool, silent)
    pool.register("a", stub, {0: GPU}, held={})
    assert place(pool, silent) == ("w1", 0)


def test_lost_start_and_status_replies_wait_for_the_original_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Pool()
    stub = machine(pool, "a")
    stub.refuse = TimeoutError("start unconfirmed")
    second = machine(pool, "b")

    def offline(simulator_id: str) -> dict:
        raise TimeoutError("worker unreachable")

    monkeypatch.setattr(stub, "view", offline)
    simulator_id = ask(pool)
    until(lambda: pool.simulator(simulator_id)["state"] != "waiting")
    assert pool.simulator(simulator_id)["state"] == "starting"
    assert pool.status()["workers"][0]["gpus"][0]["whole"]
    assert not second.started


def test_stale_worker_status_fails_without_freeing_or_reassigning(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Pool()
    stub = machine(pool, "a")
    simulator_id = ask(pool)
    assert place(pool, simulator_id) == ("w1", 0)
    second = machine(pool, "b")

    def offline(simulator_id: str) -> dict:
        raise TimeoutError("worker unreachable")

    monkeypatch.setattr(stub, "view", offline)
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 100)
    assert pool.simulator(simulator_id)["state"] == "ready"
    monkeypatch.setattr(time, "monotonic", lambda: now + 121)
    assert pool.simulator(simulator_id)["state"] == "failed"
    assert pool.status()["workers"][0]["gpus"][0]["whole"]
    assert not second.started


def test_a_request_waits_while_no_worker_has_the_cpu_memory_it_declared() -> None:
    pool = Pool()
    stub = machine(pool, "a", memory=30000)  # GPU memory for 24 such simulators, CPU memory for two
    first, second, third = (ask(pool, 4000, memory=12000) for _ in range(3))
    assert place(pool, first) == ("w1", 0) and place(pool, second) == ("w1", 0)
    assert waits(pool, third)
    assert [stub.memory[simulator_id] for simulator_id in (first, second)] == [12000, 12000]  # the worker is told
    worker = pool.status()["workers"][0]
    assert (worker["declared_cpu_memory_mib"], worker["cpu_memory_mib"]) == (24000, 30000)
    assert pool.status()["waiting"] == 1
    pool.release(first)
    assert place(pool, third) == ("w1", 0)
    assert pool.simulator(third)["state"] == "ready"


def test_a_request_goes_to_the_worker_whose_cpu_memory_has_room() -> None:
    pool = Pool()
    machine(pool, "a", memory=20000)
    machine(pool, "b", memory=64000)
    assert place(pool, ask(pool, 40000, memory=16000)) == ("w1", 0)  # the first of two empty GPUs
    # w2's GPU is the emptier one; a request that also fits w1's GPU goes there only if w1's CPU memory has room
    assert place(pool, ask(pool, 4000, memory=16000)) == ("w2", 0)
    assert place(pool, ask(pool, 4000, memory=4000)) == ("w2", 0)
    assert place(pool, ask(pool, 60000, memory=44000)) == ("w2", 0)  # w2: GPU and CPU memory now full
    assert place(pool, ask(pool, 4000, memory=4000)) == ("w1", 0)
    waiting = ask(pool, 4000, memory=4000)  # w1 has the GPU memory, not the CPU memory; w2 has neither
    assert waits(pool, waiting)


def test_cpu_memory_is_counted_only_where_it_is_declared_and_known() -> None:
    pool = Pool()
    machine(pool, "a", memory=10000)
    undeclared = [ask(pool, 4000) for _ in range(5)]  # none declares CPU memory: none is counted
    assert all(place(pool, simulator_id) == ("w1", 0) for simulator_id in undeclared)
    assert place(pool, ask(pool, 4000, memory=10000)) == ("w1", 0)
    unknown = Pool()
    machine(unknown, "b")  # a worker that could not read its CPU memory is not checked
    assert place(unknown, ask(unknown, 4000, memory=500000)) == ("w1", 0)


def test_a_request_for_more_cpu_memory_than_any_worker_of_its_group_has_fails() -> None:
    pool = Pool()
    machine(pool, "a", memory=30000)
    machine(pool, "b", memory=60000)
    too_large = ask(pool, 4000, memory=60001)
    until(lambda: pool.simulator(too_large)["state"] == "failed")
    assert "60001 MiB of CPU memory is more than any worker of its worker group has (60000 MiB)" in pool.simulator(too_large)["error"]  # fmt: skip
    assert place(pool, ask(pool, 4000, memory=60000)) == ("w2", 0)  # it held nothing back


def test_a_request_no_single_worker_of_its_group_could_hold_fails() -> None:
    pool = Pool()
    machine(pool, "a", total=80000, memory=16000)  # the GPU it needs, not the CPU memory
    machine(pool, "b", total=24000, memory=64000)  # the CPU memory it needs, not the GPU
    impossible = ask(pool, 40000, memory=32000)
    until(lambda: pool.simulator(impossible)["state"] == "failed")
    assert "no worker of its worker group has both a GPU of 40000 MiB and 32000 MiB of CPU memory" in pool.simulator(impossible)["error"]  # fmt: skip
    assert place(pool, ask(pool, 40000, memory=16000)) == ("w1", 0)  # it did not block the requests behind it
    assert place(pool, ask(pool, 24000, memory=32000)) == ("w2", 0)


def test_a_workers_report_tells_a_pool_the_cpu_memory_its_simulators_hold() -> None:
    pool = Pool()  # a pool that did not place these simulators, as after a restart
    stub = Stub()
    held = {"old": (0, 4000), "older": (0, 4000)}  # the second declared no CPU memory
    pool.register("a", stub, {0: GPU}, held=held, held_cpu_memory_mib={"old": 20000}, cpu_memory_mib=30000)
    assert pool.status()["workers"][0]["declared_cpu_memory_mib"] == 20000
    waiting = ask(pool, 4000, memory=12000)
    assert waits(pool, waiting)
    # "old" ended at its worker
    pool.register("a", stub, {0: GPU}, held={"older": (0, 4000)}, held_cpu_memory_mib={}, cpu_memory_mib=30000)
    assert place(pool, waiting) == ("w1", 0)
    with pytest.raises(ValueError, match="a worker's cpu_memory_mib is a whole number of MiB of CPU memory"):
        pool.register("b", Stub(), {0: GPU}, cpu_memory_mib="160000")


def test_a_worker_and_a_pool_of_which_one_is_from_before_cpu_memory_understand_each_other(tmp_path: Path) -> None:
    # a worker of now, a pool from before: that pool reads two values for each held simulator
    worker = Worker(root=tmp_path / "run", first_port=free_ports(8), host="127.0.0.1", gpus=[0], total_mib={0: GPU}, cpu_memory_mib=30000, poll=0.05)  # fmt: skip
    try:
        worker.start("a", 0, 4000, {"command": SLEEP}, 20000)
        report = json.loads(json.dumps(transport.registration(worker, "http://worker:8100")))
        assert report["held"] == {"a": [0, 4000]} and report["held_cpu_memory_mib"] == {"a": 20000}
    finally:
        worker.close()
    # a pool of now, a worker from before: its report says nothing of CPU memory, so the pool keeps its own count
    pool = Pool()
    stub = machine(pool, "a", memory=30000)
    first, second = ask(pool, 4000, memory=12000), ask(pool, 4000, memory=12000)
    assert place(pool, first) == ("w1", 0) and place(pool, second) == ("w1", 0)
    pool.register("a", stub, {0: GPU}, held=stub.held(), cpu_memory_mib=30000)
    assert pool.status()["workers"][0]["declared_cpu_memory_mib"] == 24000
    assert waits(pool, ask(pool, 4000, memory=12000))


def slow_machine(pool: Pool, name: str, slots: int | None, *, total: int | None = GPU) -> Stub:
    """A worker whose simulators stay `starting` until the test says they are up, with `slots` starts at once."""
    stub = Stub()
    stub.state = "starting"
    pool.register(name, stub, {0: total}, readings={"start_slots": slots, "starting": []})
    return stub


def test_a_worker_gets_no_more_simulators_than_it_starts_at_once() -> None:
    pool = Pool()
    stub = slow_machine(pool, "a", 2)
    first, second, third = ask(pool, 1000), ask(pool, 1000), ask(pool, 1000)
    place(pool, first), place(pool, second)
    assert waits(pool, third)  # its GPU has room, but both of its start slots are taken
    assert pool.status()["workers"][0] | {"starting": 2, "start_slots": 2} == pool.status()["workers"][0]
    stub.views[first]["state"] = "ready"
    pool.simulator(first)  # the caller asks for it and the pool sees it is up: a slot is free
    assert place(pool, third) == ("w1", 0)


def test_a_worker_that_registers_later_takes_what_waits_for_a_start_slot() -> None:
    pool = Pool()
    slow_machine(pool, "a", 1)
    ids = [ask(pool, 1000) for _ in range(3)]
    assert place(pool, ids[0]) == ("w1", 0)
    assert waits(pool, ids[1]) and waits(pool, ids[2])  # not queued at the first worker: they wait in the pool
    slow_machine(pool, "b", 2)
    assert {place(pool, ids[1])[0], place(pool, ids[2])[0]} == {"w2"}


def test_a_workers_report_frees_the_start_slot_of_a_simulator_nobody_asks_about() -> None:
    pool = Pool(settle=0)
    stub = slow_machine(pool, "a", 1)
    first, second = ask(pool, 1000), ask(pool, 1000)
    place(pool, first)
    assert waits(pool, second)
    pool.register("a", stub, {0: GPU}, held=stub.held(), readings={"start_slots": 1, "starting": [first]})
    assert waits(pool, second)  # the worker says it is still starting
    pool.register("a", stub, {0: GPU}, held=stub.held(), readings={"start_slots": 1, "starting": []})
    assert place(pool, second) == ("w1", 0)  # up, as the worker reports it: nobody had to ask


def test_a_report_made_before_a_simulator_reached_its_worker_keeps_its_start_slot() -> None:
    pool = Pool(settle=60)
    stub = slow_machine(pool, "a", 1)
    place(pool, ask(pool, 1000))
    pool.register("a", stub, {0: GPU}, held={}, readings={"start_slots": 1, "starting": []})  # reported a moment before
    assert waits(pool, ask(pool, 1000))


def test_a_simulator_released_or_failed_while_it_starts_frees_its_start_slot() -> None:
    pool = Pool()
    stub = slow_machine(pool, "a", 1)
    first, second, third = ask(pool, 1000), ask(pool, 1000), ask(pool, 1000)
    place(pool, first)
    assert waits(pool, second)
    pool.release(first)
    assert place(pool, second) == ("w1", 0)
    assert waits(pool, third)
    stub.views[second] = {**stub.views[second], "state": "failed", "held": False}
    pool.simulator(second)
    assert place(pool, third) == ("w1", 0)


def test_a_failed_start_keeps_its_start_slot_while_its_worker_still_stops_it() -> None:
    pool = Pool()
    stub = slow_machine(pool, "a", 1)
    first, second = ask(pool, 1000), ask(pool, 1000)
    place(pool, first)
    stub.views[first] = {**stub.views[first], "state": "failed", "takes_start_slot": True}
    pool.simulator(first)
    assert waits(pool, second)  # the worker has not stopped what the failed start left: it could not start another
    stub.views[first] = {**stub.views[first], "takes_start_slot": False, "held": False}
    pool.simulator(first)
    assert place(pool, second) == ("w1", 0)


def test_a_worker_that_does_not_say_how_many_it_starts_at_once_is_given_all_that_fits() -> None:
    pool = Pool()
    slow_machine(pool, "a", None)
    assert [place(pool, ask(pool, 1000)) for _ in range(5)] == [("w1", 0)] * 5
    pool, stub = Pool(), Stub()  # and one that reports nothing at all, as before this limit existed
    stub.state = "starting"
    pool.register("b", stub, {0: GPU})
    assert [place(pool, ask(pool, 1000)) for _ in range(5)] == [("w1", 0)] * 5


def test_status_is_one_line_per_gpu_with_what_the_worker_measured() -> None:
    pool = Pool()
    stub = machine(pool, "http://a:8099", gpus=2, group="x")
    place(pool, ask(pool, 9210, group="x"))
    place(pool, ask(pool, group="x"))
    readings = {"gpus": {"0": {"used_mib": 9100, "busy_percent": 64}}, "cpus_used": 3.25, "cpus": 28.0}
    pool.register("http://a:8099", stub, {0: GPU, 1: GPU}, worker_group="x", held=stub.held(), readings=readings)
    ask(pool, GPU, group="x")
    time.sleep(0.2)
    lines = client.table(pool.status()).splitlines()
    assert [line.split() for line in lines[:3]] == [
        ["worker", "group", "gpu", "simulators", "declared", "/", "total", "MiB", "in", "use", "MiB", "busy"],
        ["w1", "x", "0", "1", "9210", "/", "96000", "9100", "64", "%"],
        ["w1", "x", "1", "1", "whole", "GPU", "/", "96000", "-", "-"],
    ]
    assert lines[3].startswith("w1: 3.2 of 28 CPUs busy, heard from 0 s ago, http://a:8099")
    assert lines[4] == "waiting: 1"
    # a worker that knows its CPU memory: what was declared of it, and what is in use
    readings["cpu_memory_used_mib"] = 41000
    pool.register("http://a:8099", stub, {0: GPU, 1: GPU}, worker_group="x", held={"s": (0, 9210)}, held_cpu_memory_mib={"s": 12000}, readings=readings, cpu_memory_mib=160000)  # fmt: skip
    note = client.table(pool.status()).splitlines()[3]
    assert note.startswith("w1: 3.2 of 28 CPUs busy, CPU memory 12000 declared / 160000 MiB (41000 in use), heard from")


# ---- a worker: it runs the request's command and stops it. Real processes, no GPU. ----


@pytest.fixture(autouse=True)
def gpus_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """The machine that runs the tests may hide its GPUs, which a worker passes on to its simulators."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[Worker]:
    made = Worker(root=tmp_path / "run", first_port=free_ports(8), host="127.0.0.1", gpus=[0, 1], total_mib={0: GPU, 1: GPU}, poll=0.05)  # fmt: skip
    yield made
    made.close()


def up(worker: Worker, simulator_id: str, state: str = "ready") -> dict:
    """Wait until the simulator reached `state`, or ended some other way, and return its view."""
    until(lambda: worker.view(simulator_id)["state"] in (state, "failed", "expired", "released"))
    view = worker.view(simulator_id)
    assert view["state"] == state, view
    return view


def test_a_worker_runs_the_command_with_its_gpu_port_and_directory_and_returns_what_result_prints(worker: Worker) -> None:  # fmt: skip
    launch = {"command": [*SERVE, "gpu={gpu}", "id={id}", "{directory}/x", '{"json": "{braces}"}'], "ready": READY, "on_release": RESULT}  # fmt: skip
    assert worker.start("one", 1, 9210, launch)["state"] == "starting"
    view = up(worker, "one")
    directory = str(worker.root / "one")
    assert view | {"start_s": 0} == {
        "id": "one", "state": "ready", "address": f"http://127.0.0.1:{worker.first_port}", "host": "127.0.0.1",
        "port": worker.first_port, "gpu": 1, "gpu_memory_mib": 9210, "cpu_memory_mib": None, "error": None, "exit_code": None, "start_s": 0,
        "takes_start_slot": False, "held": True,
    }  # fmt: skip
    assert get(view["address"]) == {
        "gpu": "1", "port": str(worker.first_port), "id": "one", "directory": directory, "cwd": directory,
        "first_path": "/",
        "words": ["gpu=1", "id=one", f"{directory}/x", '{"json": "{braces}"}'],
    }  # fmt: skip
    assert worker.held() == {"one": (1, 9210)}
    released = worker.release("one")
    assert (released["state"], released["result"], released["held"]) == ("released", {"gpu": 1}, False)
    assert worker.held() == {}
    with pytest.raises(OSError):
        get(view["address"])
    assert worker.release("one") == released  # asked again: the same answer


def test_a_command_without_ready_is_handed_over_as_soon_as_it_runs(worker: Worker) -> None:
    worker.start("one", 0, None, {"command": SLEEP})
    view = up(worker, "one")
    assert (view["address"], view["gpu_memory_mib"]) == (f"http://127.0.0.1:{worker.first_port}", None)
    assert worker.release("one")["result"] is None


def test_a_command_that_ends_by_itself_is_reported_and_held_until_it_is_released(worker: Worker) -> None:
    script = "import pathlib, sys; pathlib.Path('score.json').write_text('{\"success\": 0.5}'); sys.exit(7)"
    worker.start("one", 0, 1000, {"command": [sys.executable, "-c", script], "on_release": ["cat", "score.json"]})
    view = up(worker, "one", "exited")
    assert (view["exit_code"], view["held"]) == (7, True)
    assert worker.held() == {"one": (0, 1000)}  # its memory stays the caller's until the caller lets go
    released = worker.release("one")
    assert (released["state"], released["exit_code"], released["result"]) == ("released", 7, {"success": 0.5})
    assert worker.held() == {}


def test_release_stops_everything_the_command_started(worker: Worker) -> None:
    script = "sleep 300 & echo $! > child.pid; exec sleep 300"
    worker.start("one", 0, 1000, {"command": ["sh", "-c", script]})
    up(worker, "one")
    pid_file = worker.root / "one" / "child.pid"
    until(pid_file.exists)
    until(lambda: pid_file.read_text().strip())
    child = int(pid_file.read_text())
    assert alive(child)
    worker.release("one")
    until(lambda: not alive(child))


def test_what_a_command_leaves_running_is_stopped_when_it_ends(worker: Worker) -> None:
    worker.start("one", 0, 1000, {"command": ["sh", "-c", "sleep 300 & echo $! > child.pid"]})
    up(worker, "one", "exited")
    until(lambda: not alive(int((worker.root / "one" / "child.pid").read_text())))


def test_a_result_that_is_not_json_or_fails_is_still_a_release(worker: Worker) -> None:
    worker.start("text", 0, 1000, {"command": SLEEP, "on_release": ["echo", "9 of 10"]})
    worker.start("fails", 0, 1000, {"command": SLEEP, "on_release": ["sh", "-c", "echo no score >&2; exit 2"]})
    up(worker, "text")
    up(worker, "fails")
    assert worker.release("text")["result"] == {"output": "9 of 10\n"}
    failed = worker.release("fails")
    assert (failed["state"], failed["result"]) == ("released", None)
    assert failed["error"] == "no result: the on_release command exited with 2: no score\n"
    assert worker.held() == {}


def test_an_on_release_command_gets_the_time_its_request_allows_and_no_more(worker: Worker) -> None:
    slow = ["sh", "-c", "sleep 1; echo done"]
    worker.start("enough", 0, 1000, {"command": SLEEP, "on_release": slow, "on_release_timeout": 30})
    worker.start("short", 0, 1000, {"command": SLEEP, "on_release": slow, "on_release_timeout": 0.2})
    up(worker, "enough")
    up(worker, "short")
    assert worker.release("enough")["result"] == {"output": "done\n"}
    cut = worker.release("short")
    assert (cut["state"], cut["result"]) == ("released", None)
    assert cut["error"] == "no result: the on_release command took more than 0 s"
    assert worker.held() == {}


def test_what_a_result_command_leaves_running_is_stopped(worker: Worker) -> None:
    result = ["sh", "-c", "sleep 300 > /dev/null 2>&1 & echo $! > result.pid; echo 7"]
    worker.start("one", 0, 1000, {"command": SLEEP, "on_release": result})
    up(worker, "one")
    assert worker.release("one")["result"] == 7
    until(lambda: not alive(int((worker.root / "one" / "result.pid").read_text())), seconds=2)


def test_worker_keeps_pool_token_out_of_simulator(worker: Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIMULATOR_POOL_TOKEN", "worker-only")
    command = [sys.executable, "-c", "import os, time; assert 'SIMULATOR_POOL_TOKEN' not in os.environ; time.sleep(60)"]
    result = ["sh", "-c", "echo token=${SIMULATOR_POOL_TOKEN-unset}"]
    worker.start("one", 0, 1000, {"command": command, "on_release": result})
    up(worker, "one")
    assert worker.release("one")["result"] == {"output": "token=unset\n"}


def test_a_simulator_numbers_gpus_as_nvidia_smi_does(worker: Worker) -> None:
    result = ["sh", "-c", "echo $CUDA_DEVICE_ORDER $CUDA_VISIBLE_DEVICES"]
    worker.start("one", 1, 1000, {"command": SLEEP, "on_release": result})
    up(worker, "one")
    assert worker.release("one")["result"] == {"output": "PCI_BUS_ID 1\n"}


def test_stop_returns_once_nothing_of_the_process_group_runs(tmp_path: Path) -> None:
    # the child ignores SIGTERM, so it outlives the leader until the group is killed
    script = "(trap '' TERM; sleep 300) & echo $! > child.pid; exec sleep 300"
    process = subprocess.Popen(["sh", "-c", script], cwd=tmp_path, start_new_session=True)
    until(lambda: (tmp_path / "child.pid").exists() and (tmp_path / "child.pid").read_text().strip())
    child = int((tmp_path / "child.pid").read_text())
    assert alive(child)
    worker_module.stop(process)
    assert process.returncode is not None and not worker_module._group_runs(process.pid)
    if Path("/proc/self/stat").exists():  # Linux: by now it is gone, or it exited and waits to be reaped
        try:
            assert Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            pass
    else:
        until(lambda: not alive(child), seconds=2)


def test_an_ended_simulators_directory_is_removed_with_its_record(tmp_path: Path) -> None:
    worker = Worker(root=tmp_path, first_port=free_ports(2), gpus=[0], total_mib={0: GPU}, poll=0.05, keep_ended=0.3)
    try:
        worker.start("one", 0, 1000, {"command": SLEEP})
        up(worker, "one")
        assert (tmp_path / "one" / "simulator.log").exists()
        worker.release("one")
        assert (tmp_path / "one").exists()  # kept a while: an error names its log
        until(lambda: not (tmp_path / "one").exists())
        with pytest.raises(KeyError):
            worker.view("one")
    finally:
        worker.close()


def test_closing_a_worker_stops_the_result_command_and_its_children(worker: Worker) -> None:
    result = ["sh", "-c", "sleep 5 & echo $$ $! > result.pids; wait"]
    worker.start("one", 0, 1000, {"command": SLEEP, "on_release": result})
    up(worker, "one")
    with ThreadPoolExecutor(max_workers=1) as executor:
        release = executor.submit(worker.release, "one")
        pids = worker.root / "one" / "result.pids"
        until(lambda: pids.exists() and len(pids.read_text().split()) == 2, seconds=3)
        parent, child = map(int, pids.read_text().split())
        assert alive(parent) and alive(child)
        worker.close()
        assert not alive(parent)
        until(lambda: not alive(child), seconds=2)
        view = release.result(timeout=2)
    assert (view["state"], view["error"], view["held"]) == ("expired", "the worker closed", False)


def test_a_command_that_ends_before_its_ready_url_answers_is_tried_once_more_then_fails(worker: Worker) -> None:
    worker.start("one", 0, 1000, {"command": ["sh", "-c", "echo cannot find the scene; exit 3"], "ready": READY})
    view = up(worker, "one", "failed")
    assert "exited with 3 before" in view["error"] and "cannot find the scene" in view["error"]
    assert sorted(path.name for path in worker.root.iterdir()) == ["one", "one-2"]
    assert view["held"] is False and worker.held() == {}


def test_a_program_that_is_not_installed_fails_the_simulator(worker: Worker) -> None:
    worker.start("one", 0, 1000, {"command": ["no-such-simulator-program"]})
    assert "no-such-simulator-program" in up(worker, "one", "failed")["error"]
    assert worker.held() == {}


def test_a_ready_url_that_never_answers_fails_after_the_start_timeout(tmp_path: Path) -> None:
    worker = Worker(root=tmp_path, first_port=free_ports(2), gpus=[0], total_mib={0: GPU}, poll=0.05, start_timeout=0.3, start_attempts=1)  # fmt: skip
    try:
        worker.start("one", 0, 1000, {"command": SLEEP, "ready": READY})
        assert "did not answer within 0 s" in up(worker, "one", "failed")["error"]
    finally:
        worker.close()


def test_a_worker_refuses_what_its_gpu_has_no_memory_for(worker: Worker) -> None:
    worker.start("a", 0, 60000, {"command": SLEEP})
    with pytest.raises(ValueError, match="GPU 0 has 36000 MiB undeclared, not 40000"):
        worker.start("b", 0, 40000, {"command": SLEEP})
    with pytest.raises(ValueError, match="GPU 0 is not empty"):
        worker.start("c", 0, None, {"command": SLEEP})
    worker.start("whole", 1, None, {"command": SLEEP})
    with pytest.raises(ValueError, match="GPU 1 is taken whole"):
        worker.start("d", 1, 1, {"command": SLEEP})
    with pytest.raises(ValueError, match="no GPU 5"):
        worker.start("e", 5, 1, {"command": SLEEP})
    with pytest.raises(ValueError, match="started before"):
        worker.start("a", 0, 1, {"command": SLEEP})
    worker.start("fits", 0, 36000, {"command": SLEEP})
    assert worker.held() == {"a": (0, 60000), "whole": (1, None), "fits": (0, 36000)}
    with pytest.raises(KeyError):
        worker.view("b")


def test_a_worker_refuses_what_its_cpu_memory_has_no_room_for(tmp_path: Path) -> None:
    worker = Worker(root=tmp_path / "run", first_port=free_ports(8), host="127.0.0.1", gpus=[0], total_mib={0: GPU}, cpu_memory_mib=30000, poll=0.05)  # fmt: skip
    try:
        assert worker.start("a", 0, 4000, {"command": SLEEP}, 20000)["cpu_memory_mib"] == 20000
        with pytest.raises(ValueError, match="the worker has 10000 MiB of CPU memory undeclared, not 12000"):
            worker.start("b", 0, 4000, {"command": SLEEP}, 12000)
        worker.start("undeclared", 0, 4000, {"command": SLEEP})  # reserves none, so it is not counted
        worker.start("fits", 0, 4000, {"command": SLEEP}, 10000)
        assert worker.held() == {"a": (0, 4000), "undeclared": (0, 4000), "fits": (0, 4000)}
        assert worker.held_cpu_memory_mib() == {"a": 20000, "fits": 10000}
        with pytest.raises(ValueError, match="cpu_memory_mib is a whole number of MiB of CPU memory; got -1"):
            worker.start("wrong", 0, 4000, {"command": SLEEP}, -1)
        assert worker.status()["cpu_memory_mib"] == 30000
        worker.release("a")
        until(lambda: "a" not in worker.held())
        worker.start("after", 0, 4000, {"command": SLEEP}, 20000)  # the released simulator's CPU memory is free
    finally:
        worker.close()


def test_a_worker_reads_its_cpu_memory_from_its_container_or_the_machine(tmp_path: Path) -> None:
    process, root, machine_file = tmp_path / "cgroup", tmp_path / "sys", tmp_path / "meminfo"
    root.mkdir()
    limit = root / "memory.max"
    assert worker_module.cpu_memory_limit_mib(process, root, machine_file) is None  # nothing can be read
    machine_file.write_text("MemTotal:       1056458752 kB\nMemFree:        900000000 kB\n")
    assert (
        worker_module.cpu_memory_limit_mib(process, root, machine_file) == 1031698
    )  # no container limit: the machine's
    process.write_text("0::/\n")  # a container: its cgroup is the root it sees
    limit.write_text("max\n")
    assert worker_module.cpu_memory_limit_mib(process, root, machine_file) == 1031698
    limit.write_text(f"{160 * 2**30}\n")
    assert worker_module.cpu_memory_limit_mib(process, root, machine_file) == 163840  # the container's limit
    assert worker_module.cpu_memory_used_mib(process, root) is None
    (root / "memory.current").write_text(f"{100 * 2**30}\n")
    (root / "memory.stat").write_text(f"anon {60 * 2**30}\nfile {40 * 2**30}\ninactive_file {30 * 2**30}\n")
    assert worker_module.cpu_memory_used_mib(process, root) == 70 * 1024  # without the file cache the kernel can drop
    process.write_text("0::/kubepods/burstable/pod1/c1\n")  # a container that is shown its cgroup's path on the host
    assert worker_module.cpu_memory_limit_mib(process, root, machine_file) == 163840
    assert worker_module.cpu_memory_used_mib(process, root) == 70 * 1024


def test_a_worker_outside_a_container_reads_the_limit_of_its_own_cgroup(tmp_path: Path) -> None:
    process, root, machine_file = tmp_path / "cgroup", tmp_path / "sys", tmp_path / "meminfo"
    machine_file.write_text("MemTotal:       1056458752 kB\n")
    # cgroup v2, a Slurm job: the root has no limit file, the job has the limit, the step the worker runs in has none
    job = root / "system.slice/slurmstepd.scope/job_7"
    (job / "step_0").mkdir(parents=True)
    process.write_text("0::/system.slice/slurmstepd.scope/job_7/step_0\n")
    (job / "memory.max").write_text(f"{64 * 2**30}\n")
    (job / "step_0/memory.max").write_text("max\n")
    (job / "memory.current").write_text(f"{20 * 2**30}\n")
    (job / "memory.stat").write_text(f"inactive_file {4 * 2**30}\n")
    (job / "step_0/memory.current").write_text(f"{1 * 2**30}\n")
    (job / "step_0/memory.stat").write_text("inactive_file 0\n")
    assert worker_module.cpu_memory_limit_mib(process, root, machine_file) == 64 * 1024
    assert worker_module.cpu_memory_used_mib(process, root) == 16 * 1024  # of the cgroup that has the limit
    (job / "step_0/memory.max").write_text(f"{8 * 2**30}\n")  # the smallest limit on the way up binds
    assert worker_module.cpu_memory_limit_mib(process, root, machine_file) == 8 * 1024
    assert worker_module.cpu_memory_used_mib(process, root) == 1024
    # cgroup v1, a systemd service: other file names, and "no limit" is a huge number
    v1, service = tmp_path / "v1", tmp_path / "v1/memory/system.slice/pool-worker.service"
    service.mkdir(parents=True)
    process.write_text("12:cpu,cpuacct:/system.slice\n9:memory:/system.slice/pool-worker.service\n0::/system.slice\n")
    (service / "memory.limit_in_bytes").write_text(f"{2**63 - 4096}\n")
    (service / "memory.usage_in_bytes").write_text(f"{10 * 2**30}\n")
    (service / "memory.stat").write_text(f"inactive_file 0\ntotal_inactive_file {2 * 2**30}\n")
    assert worker_module.cpu_memory_limit_mib(process, v1, machine_file) == 1031698  # no limit: the machine's
    assert worker_module.cpu_memory_used_mib(process, v1) == 8 * 1024
    (service / "memory.limit_in_bytes").write_text(f"{32 * 2**30}\n")
    assert worker_module.cpu_memory_limit_mib(process, v1, machine_file) == 32 * 1024
    # a limit above what the machine has: the machine's memory binds
    machine_file.write_text(f"MemTotal:       {16 * 2**20} kB\n")
    assert worker_module.cpu_memory_limit_mib(process, v1, machine_file) == 16 * 1024


@pytest.mark.parametrize("unified", [True, False])
def test_a_worker_finds_its_cgroup_where_the_mount_shows_it(tmp_path: Path, unified: bool) -> None:
    # The mount shows the hierarchy below /job, so the worker's cgroup /job/worker is the mount's directory "worker".
    process, mounted, machine_file = tmp_path / "proc/cgroup", tmp_path / "mounted", tmp_path / "meminfo"
    (mounted / "worker").mkdir(parents=True)
    process.parent.mkdir()
    machine_file.write_text("MemTotal:       1056458752 kB\n")
    limit, usage = ("memory.max", "memory.current") if unified else ("memory.limit_in_bytes", "memory.usage_in_bytes")
    process.write_text("0::/job/worker\n" if unified else "9:memory:/job/worker\n")
    kind = "cgroup2 cgroup2 rw" if unified else "cgroup cgroup rw,memory"
    name = str(mounted).replace(" ", "\\040")
    (process.parent / "mountinfo").write_text(f"36 25 0:31 /job {name} rw,nosuid - {kind}\n")
    (mounted / limit).write_text(f"{64 * 2**30}\n")  # the job's limit
    (mounted / "worker" / limit).write_text(f"{16 * 2**30}\n")  # the worker's own, tighter
    (mounted / "worker" / usage).write_text(f"{3 * 2**30}\n")
    (mounted / "worker/memory.stat").write_text("inactive_file 0\ntotal_inactive_file 0\n")
    elsewhere = tmp_path / "sys"  # where the cgroup is looked for without the mount: not there
    assert worker_module.cpu_memory_limit_mib(process, elsewhere, machine_file) == 16 * 1024
    assert worker_module.cpu_memory_used_mib(process, elsewhere) == 3 * 1024
    (process.parent / "mountinfo").unlink()  # unreadable: as before, the cgroup's path below the given root
    assert worker_module.cpu_memory_limit_mib(process, elsewhere, machine_file) == 1031698


def test_each_simulator_gets_the_lowest_free_port(worker: Worker) -> None:
    first = worker.first_port
    with socket.socket() as busy:
        busy.bind(("0.0.0.0", first + 1))  # another program's
        ports = [worker.start(name, 0, 1000, {"command": SLEEP})["port"] for name in "abc"]
        assert ports == [first, first + 2, first + 3]
        up(worker, "a")
        worker.release("a")
        assert worker.start("d", 0, 1000, {"command": SLEEP})["port"] == first  # free again


def test_files_are_unpacked_into_the_simulators_directory(worker: Worker, tmp_path: Path) -> None:
    (tmp_path / "task").mkdir()
    (tmp_path / "task" / "scene.txt").write_text("a table and a cup")
    launch = {"command": SLEEP, "files": client.pack(tmp_path, ["task"]), "on_release": ["cat", "task/scene.txt"]}
    worker.start("one", 0, 1000, launch)
    up(worker, "one")
    assert worker.release("one")["result"] == {"output": "a table and a cup"}


def test_a_simulator_held_too_long_is_stopped(tmp_path: Path) -> None:
    worker = Worker(root=tmp_path, first_port=free_ports(2), gpus=[0], total_mib={0: GPU}, poll=0.05, release_timeout=0.3)  # fmt: skip
    try:
        worker.start("one", 0, 1000, {"command": SLEEP})
        view = up(worker, "one", "expired")
        assert view["error"] == "not released within 0 s"
        until(lambda: worker.held() == {})
    finally:
        worker.close()


def test_a_simulator_released_while_it_starts_is_stopped_and_its_memory_freed(worker: Worker) -> None:
    worker.start("one", 0, 1000, {"command": SLEEP, "ready": READY})  # never answers
    until(lambda: (worker.root / "one" / "simulator.log").exists())
    released = worker.release("one")
    assert (released["state"], released["result"], released["held"]) == ("released", None, False)
    assert worker.held() == {}


def test_only_so_many_simulators_start_at_once(tmp_path: Path) -> None:
    worker = Worker(root=tmp_path, first_port=free_ports(4), gpus=[0], total_mib={0: GPU}, poll=0.05, starts_at_once=1)  # fmt: skip
    try:
        worker.start("slow", 0, 1000, {"command": SLEEP, "ready": READY})  # never up: it keeps the turn
        worker.start("next", 0, 1000, {"command": SERVE, "ready": READY})
        until(lambda: (tmp_path / "slow" / "simulator.log").exists())
        time.sleep(0.3)
        assert not (tmp_path / "next").exists()  # not begun, though its memory is already taken
        assert worker.held() == {"slow": (0, 1000), "next": (0, 1000)}
        worker.release("slow")
        up(worker, "next")
    finally:
        worker.close()


def test_a_failed_start_takes_its_start_slot_until_what_it_left_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped, stop = threading.Event(), worker_module.stop

    def slow_stop(process: subprocess.Popen, grace: float = 10) -> None:
        stopped.wait(20)
        stop(process, grace)

    monkeypatch.setattr(worker_module, "stop", slow_stop)
    worker = Worker(root=tmp_path, first_port=free_ports(2), gpus=[0], total_mib={0: GPU}, poll=0.05, starts_at_once=1, start_attempts=1)  # fmt: skip
    try:
        worker.start("one", 0, 1000, {"command": ["false"], "ready": READY})  # exits before it answers
        until(lambda: worker.view("one")["state"] == "failed")
        assert worker.view("one")["takes_start_slot"] and worker.readings()["starting"] == ["one"]
        stopped.set()
        until(lambda: not worker.view("one")["takes_start_slot"])
        assert worker.readings()["starting"] == []
    finally:
        stopped.set()
        worker.close()


def test_closing_a_worker_stops_its_simulators_and_refuses_new_ones(tmp_path: Path) -> None:
    worker = Worker(root=tmp_path, first_port=free_ports(2), gpus=[0], total_mib={0: GPU}, poll=0.05)
    worker.start("one", 0, 1000, {"command": SLEEP})
    up(worker, "one")
    process = worker.simulator("one").process
    worker.close()
    assert process is not None
    assert process.poll() is not None and worker.view("one")["state"] == "expired"
    with pytest.raises(ValueError, match="closing"):
        worker.start("two", 0, 1000, {"command": SLEEP})


def test_shutdown_overlaps_grace_periods_for_slow_simulators(worker: Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    # Scale down the real grace period: eight sequential stops would take at least four seconds.
    monkeypatch.setattr(worker_module, "stop", partial(worker_module.stop, grace=0.5))
    script = (
        "import pathlib, signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path('ready').touch(); signal.pause()"
    )
    ids = [str(i) for i in range(8)]
    for simulator_id in ids:
        worker.start(simulator_id, 0, 1000, {"command": [sys.executable, "-c", script]})
    until(lambda: all((worker.root / name / "ready").exists() for name in ids))
    processes = [worker.simulator(name).process for name in ids]
    started = time.monotonic()
    worker.close()
    assert time.monotonic() - started < 3
    assert all(process is not None and process.returncode == -signal.SIGKILL for process in processes)
    assert not worker.held()


def test_a_worker_measures_its_gpus_with_nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_nvidia_smi(tmp_path, monkeypatch)
    worker = Worker(root=tmp_path / "run", first_port=free_ports(2), poll=0.05)
    try:
        assert worker.total_mib == {0: 81920, 1: None}  # GPU 1 does not say
        assert worker.readings()["gpus"] == {0: {"used_mib": 9100, "busy_percent": 64}}
    finally:
        worker.close()


def test_a_worker_is_given_gpus_by_index_or_uuid_and_refuses_one_it_cannot_find(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_nvidia_smi(tmp_path, monkeypatch)
    assert worker_module.local_gpus() == [0, 1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b,0")
    assert worker_module.local_gpus() == [1, 0]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-c")
    with pytest.raises(RuntimeError, match="'GPU-c', which nvidia-smi does not list"):  # not GPU 0: it is not ours
        worker_module.local_gpus()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-")
    with pytest.raises(RuntimeError, match="'GPU-', which is the start of 2 GPUs' UUIDs"):  # not both: one was given
        worker_module.local_gpus()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("PATH", str(tmp_path / "no-nvidia-smi"))
    assert worker_module.local_gpus() == [0]  # a machine without GPUs: one place for simulators that need none


def test_a_worker_whose_gpus_are_hidden_hides_them_from_its_simulators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_nvidia_smi(tmp_path, monkeypatch)  # the machine has two GPUs
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # and this worker was given none of them
    worker = Worker(root=tmp_path / "run", first_port=free_ports(4), host="127.0.0.1", poll=0.05)
    try:
        assert worker.total_mib == {0: None}  # one place, with no GPU's memory
        assert worker.readings()["gpus"] == {}
        worker.start(
            "one", 0, None, {"command": SLEEP, "on_release": ["sh", "-c", "echo visible=$CUDA_VISIBLE_DEVICES."]}
        )
        up(worker, "one")
        assert worker.release("one")["result"] == {"output": "visible=.\n"}
    finally:
        worker.close()


# ---- over HTTP: a caller, the pool, and a worker on "another machine". ----


def test_a_truncated_heartbeat_reply_is_retried_until_timeout() -> None:
    attempts = 0

    def register() -> None:
        nonlocal attempts
        attempts += 1
        raise http.client.IncompleteRead(b"{")

    transport.keep_registered(register, every=0.01, give_up_after=0.1)
    assert attempts > 1


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[str, Pool, Worker]]:
    """A pool and a worker that joined it, each behind its own HTTP server, with a token."""
    pool_port, worker_port = free_ports(1), free_ports(8)
    pool, token = Pool(), "secret"
    worker = Worker(root=tmp_path / "run", first_port=worker_port + 1, host="127.0.0.1", gpus=[0], total_mib={0: GPU}, cpu_memory_mib=64000, poll=0.05)  # fmt: skip
    servers = [
        transport.serve(transport.pool_api(pool, token), pool_port, token),
        transport.serve(transport.worker_api(worker), worker_port, token),
    ]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{pool_port}"
    client.call("POST", f"{url}/workers", token, transport.registration(worker, f"http://127.0.0.1:{worker_port}"))
    yield url, pool, worker
    worker.close()
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("path", ["", "health", "//host/health", "http://host/health"])
def test_acquire_requires_a_path_for_the_health_check(path: str) -> None:
    with pytest.raises(ValueError, match="health_path"):
        client.acquire("http://127.0.0.1:0", command=SERVE, health_path=path)


def test_a_command_that_exits_ships_a_python_package_and_leaves_its_result(served: tuple, tmp_path: Path) -> None:
    url, _, worker = served
    package = tmp_path / "suite" / "sim"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("score = 42")
    (package / "run.py").write_text(
        "from pathlib import Path\n"
        "from suite import score\n"
        "assert Path('suite/sim/options.yaml').is_file()\n"
        "assert not Path('suite/sim/test_run.py').exists()\n"
        "Path('score').write_text(str(score))\n"
    )
    (package / "options.yaml").touch()
    (package / "test_run.py").touch()
    with client.acquire(
        url,
        command=[sys.executable, "-m", "suite.sim.run"],
        files=client.pack_source(tmp_path, ["suite/sim"]),
        on_release=["cat", "score"],
        token="secret",
        poll=0.05,
    ) as simulator:
        assert simulator.wait(poll=0.05)["exit_code"] == 0
    assert simulator["result"] == 42
    assert not worker.held()


def test_waiting_for_a_command_releases_on_timeout_and_tells_its_exit_code_and_a_result_failure(served: tuple) -> None:
    url, _, worker = served
    acquire = partial(client.acquire, url, token="secret", poll=0.05)
    with pytest.raises(TimeoutError, match="still runs"), acquire(command=SLEEP) as simulator:
        simulator.wait(timeout=0.1, poll=0.05)
    assert not worker.held()
    with acquire(command=[sys.executable, "-c", "raise SystemExit(7)"]) as simulator:
        assert simulator.wait(poll=0.05)["exit_code"] == 7
    assert not worker.held()
    with acquire(command=["true"], on_release=["false"]) as simulator:
        simulator.wait(poll=0.05)
    assert "no result" in simulator["error"]
    assert not worker.held()


def test_a_caller_gets_a_simulator_from_a_worker_on_another_machine_and_releases_it(served: tuple) -> None:
    url, _, worker = served
    with client.acquire(
        url, command=SERVE, health_path="/spec", on_release=RESULT, gpu_memory_mib=9210, cpu_memory_mib=12000, token="secret", poll=0.05
    ) as simulator:  # fmt: skip
        response = get(simulator["address"])
        assert response["gpu"] == "0"
        assert response["first_path"] == "/spec"
        assert (simulator["state"], simulator["worker"], simulator["gpu"], simulator["gpu_memory_mib"]) == ("ready", "w1", 0, 9210)  # fmt: skip
        gpu = client.status(url, token="secret")["workers"][0]["gpus"][0]
        assert (gpu["simulators"], gpu["declared_mib"], gpu["total_mib"]) == (1, 9210, GPU)
        assert simulator["cpu_memory_mib"] == 12000 and worker.held() == {simulator["id"]: (0, 9210)}
        assert worker.held_cpu_memory_mib() == {simulator["id"]: 12000}
        assert client.status(url, token="secret")["workers"][0]["declared_cpu_memory_mib"] == 12000
        assert "9210 / 96000" in client.table(client.status(url, token="secret"))
    assert (simulator["state"], simulator["result"]) == ("released", {"gpu": 0})
    assert worker.held() == {}
    assert client.status(url, token="secret")["workers"][0]["gpus"][0]["simulators"] == 0


def test_acquire_and_wait_survive_lost_worker_status_replies(
    served: tuple[str, Pool, Worker], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, _, worker = served
    view = transport.RemoteWorker.view
    drop_next = True

    def intermittent(remote: transport.RemoteWorker, simulator_id: str) -> dict:
        nonlocal drop_next
        if drop_next:
            drop_next = False
            raise TimeoutError("lost status reply")
        return view(remote, simulator_id)

    monkeypatch.setattr(transport.RemoteWorker, "view", intermittent)
    with client.acquire(url, command=SERVE, health_path="/health", token="secret", poll=0.05, timeout=10) as simulator:
        assert not drop_next
        assert get(simulator["address"])["id"] == simulator["id"]
        drop_next = True
        with pytest.raises(TimeoutError, match="still runs"):
            simulator.wait(timeout=0.3, poll=0.05)
        assert not drop_next
        assert simulator["state"] == "ready"
    assert not worker.held()


def test_retry_after_truncated_worker_reply_returns_the_original_result(
    served: tuple[str, Pool, Worker], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, pool, worker = served
    simulator = client.acquire(url, command=SLEEP, on_release=RESULT, gpu_memory_mib=1000, token="secret", poll=0.05)
    call = client.call

    def truncated_reply(method: str, url: str, token: str | None, body: dict | None, timeout: float) -> dict:
        call(method, url, token, body, timeout)
        raise http.client.IncompleteRead(b"{")

    with monkeypatch.context() as patch:
        patch.setattr(client, "call", truncated_reply)
        assert pool.release(simulator["id"])["state"] == "failed"
    assert not worker.held()
    released = client.release(url, simulator["id"], token="secret")
    assert released["result"] == {"gpu": 0}
    assert pool.status()["workers"][0]["gpus"][0]["simulators"] == 0


def test_a_simulator_is_released_when_the_callers_code_fails(served: tuple) -> None:
    url, _, worker = served
    with pytest.raises(ZeroDivisionError):
        with client.acquire(url, command=SLEEP, gpu_memory_mib=1000, token="secret", poll=0.05):
            raise ZeroDivisionError
    assert worker.held() == {}


def test_a_caller_can_wait_for_a_command_that_runs_to_its_end(served: tuple) -> None:
    url, _, _ = served
    command = ["sh", "-c", "sleep 0.3; echo 0.8 > score; exit 0"]
    with client.acquire(url, command=command, on_release=["cat", "score"], gpu_memory_mib=1000, token="secret", poll=0.05) as run:  # fmt: skip
        run.wait(timeout=20, poll=0.05)
        assert (run["state"], run["exit_code"]) == ("exited", 0)
    assert run["result"] == 0.8
    with client.acquire(url, command=SLEEP, gpu_memory_mib=1000, token="secret", poll=0.05) as never:
        with pytest.raises(TimeoutError, match="still runs after 0 s"):
            never.wait(timeout=0.2, poll=0.05)


def test_a_simulator_that_cannot_start_or_is_not_up_in_time_is_withdrawn(served: tuple) -> None:
    url, pool, worker = served
    with pytest.raises(RuntimeError, match="could not start a simulator: failed: .*no-such-program"):
        client.acquire(url, command=["no-such-program"], gpu_memory_mib=1000, token="secret", poll=0.05)
    with pytest.raises(TimeoutError, match="no simulator within 0 s"):
        client.acquire(
            url, command=SLEEP, health_path="/health", gpu_memory_mib=1000, token="secret", poll=0.05, timeout=0.3
        )
    until(lambda: worker.held() == {})
    with pytest.raises(TimeoutError):  # more than the GPU has left: it waits, and its place in the queue is given up
        with client.acquire(url, command=SLEEP, gpu_memory_mib=GPU, token="secret", poll=0.05):
            client.acquire(url, command=SLEEP, gpu_memory_mib=1, token="secret", poll=0.05, timeout=0.3)
    assert pool.status()["waiting"] == 0


def test_a_request_is_signed_with_the_token_and_its_signature_is_accepted_once(
    served: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, _, _ = served
    sent, urlopen = [], urllib.request.urlopen
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, **how: sent.append(request) or urlopen(request, **how)
    )
    client.status(url, token="secret")
    read = sent[0].get_header("Authorization")  # what someone reading the traffic has
    assert read.startswith("Signature ") and "secret" not in read

    def ask(authorization: str, path: str = "/status") -> int:
        request = urllib.request.Request(url + path, headers={"Authorization": authorization})
        try:
            with urlopen(request, timeout=10) as answer:
                return answer.status
        except urllib.error.HTTPError as refused:
            return refused.code

    def signed(path: str = "/status", stamp: str | None = None) -> str:
        return "Signature " + client.signature("secret", "GET", path, b"", stamp)

    assert ask(read) == 401  # the same request again
    assert ask("Bearer secret") == 401  # the token itself is not a way in
    assert ask(signed(stamp=f"{time.time() - 2 * transport.SIGNATURE_S:.0f}-0")) == 401  # an old request
    assert ask(signed("/status"), "/simulators/any") == 401  # a signature made for another request
    assert ask(signed()) == 200


def test_a_server_bounds_what_it_reads_before_it_knows_the_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport, "READ_S", 0.3)
    port = free_ports(1)
    server = transport.serve(lambda method, parts, body: {}, port, "secret")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for announced, answer in ((transport.MAX_BODY + 1, b" 413 "), (10, b"")):
            began = time.monotonic()
            with socket.create_connection(("127.0.0.1", port), timeout=10) as peer:
                peer.sendall(f"POST /simulators HTTP/1.0\r\nContent-Length: {announced}\r\n\r\n".encode())
                received = peer.recv(200)  # nothing more is sent: neither request has its body
            assert (answer in received if answer else received == b"") and time.monotonic() - began < 5
    finally:
        server.shutdown()
        server.server_close()


def test_the_servers_refuse_a_wrong_token_and_say_what_is_wrong_with_a_request(served: tuple) -> None:
    url, _, _ = served
    for token in (None, "wrong"):
        with pytest.raises(urllib.error.HTTPError) as refused:
            client.status(url, token=token)
        assert refused.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as bad:
        client.call("POST", f"{url}/simulators", "secret", {"command": ["sim"], "gpu_memory_gb": 9})
    assert bad.value.code == 400 and "unknown fields ['gpu_memory_gb']" in bad.value.read().decode()
    with pytest.raises(urllib.error.HTTPError) as missing:
        client.call("GET", f"{url}/simulators/no-such-id", "secret")
    assert missing.value.code == 404


def test_the_token_comes_from_the_environment_when_it_is_not_given(served: tuple, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    url, _, _ = served
    monkeypatch.setenv("SIMULATOR_POOL_TOKEN", "secret")
    assert client.status(url)["waiting"] == 0


def run_module(*arguments: str, token: str | None = None) -> subprocess.Popen:
    environment = {key: value for key, value in os.environ.items() if key != "SIMULATOR_POOL_TOKEN"}
    environment |= {"SIMULATOR_POOL_TOKEN": token} if token else {}
    return subprocess.Popen([sys.executable, "-m", MODULE, *arguments], env=environment, cwd=REPOSITORY)


@pytest.mark.parametrize("apart", [False, True], ids=["one process", "a worker that joins"])
def test_the_command_line_runs_the_pool_and_a_worker_in_one_process_or_apart(
    tmp_path: Path, apart: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_nvidia_smi(tmp_path, monkeypatch)  # the worker's own discovery of its GPUs, on a host without any
    port, worker_port = free_ports(1), free_ports(8)
    url = f"http://127.0.0.1:{port}"
    a_machine = ["--root", str(tmp_path / "run"), "--worker-group", "x"]
    if apart:
        processes = [
            run_module("--port", str(port)),
            run_module("--join", url, "--port", str(worker_port), *a_machine),
        ]
    else:
        processes = [run_module("--port", str(port), "--first-port", str(worker_port), "--host", "127.0.0.1", *a_machine)]  # fmt: skip
    try:

        def status() -> dict | None:
            try:
                return client.status(url)
            except OSError:
                return None

        until(lambda: (status() or {}).get("workers"), seconds=60)
        gpus = client.status(url)["workers"][0]["gpus"]
        assert [(gpu["gpu"], gpu["total_mib"], gpu["used_mib"], gpu["busy_percent"]) for gpu in gpus] == [
            (0, 81920, 9100, 64),
            (1, None, None, None),
        ]  # fmt: skip
        with client.acquire(
            url, command=SERVE, health_path="/", on_release=RESULT, gpu_memory_mib=9210, worker_group="x", poll=0.05, timeout=60
        ) as simulator:  # fmt: skip
            assert get(simulator["address"])["gpu"] == "0"
            with client.acquire(url, command=SLEEP, worker_group="x", poll=0.05, timeout=60) as whole:
                assert whole["gpu"] == 1  # the GPU whose memory nvidia-smi does not give takes it
            shown = subprocess.run([sys.executable, "-m", MODULE, "--status", url], cwd=REPOSITORY, capture_output=True, text=True, check=True)  # fmt: skip
            assert "w1      x      0    1           9210 / 81920          9100        64 %" in shown.stdout
            assert shown.stdout.rstrip().endswith("waiting: 0")
        assert simulator["result"] == {"gpu": 0}
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait(timeout=30)

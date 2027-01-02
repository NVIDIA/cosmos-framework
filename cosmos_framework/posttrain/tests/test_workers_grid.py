# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""dp_aligned mapping + GridBackend mesh fan-out."""

from __future__ import annotations

import importlib
import os
import sys
import sysconfig
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.workers.grid import _actor_pythonpath, dp_aligned


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_aligned_identity_same_shape():
    m = dp_aligned((2, 2), (2, 2))
    assert m == {(0, 0): [(0, 0)], (0, 1): [(0, 1)], (1, 0): [(1, 0)], (1, 1): [(1, 1)]}


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_aligned_rank_mirror_when_producer_has_fewer_ranks():
    # consumer 2 ranks, producer 1 rank -> rank axis mirrors to producer rank-0
    m = dp_aligned((2, 1), (2, 2))
    assert m[(0, 1)] == [(0, 0)] and m[(1, 1)] == [(1, 0)]


@pytest.mark.L0
@pytest.mark.CPU
def test_actor_pythonpath_keeps_explicit_entries_and_drops_interpreter_owned_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.posttrain.workers.grid as grid

    monkeypatch.setattr(grid, "_interpreter_owned_roots", lambda: ("/py/lib", "/venv/site-packages"))
    monkeypatch.setenv("PYTHONPATH", "/repo:/reward:/repo:/venv/site-packages")
    monkeypatch.setattr(
        sys,
        "path",
        [
            "/repo",
            "/py/lib",
            "/py/lib/lib-dynload",
            "/venv/site-packages",
            "__editable__.pkg-1.0.finder.__path_hook__",
            "/driver-only",
        ],
    )

    assert _actor_pythonpath(None) == ("/repo", "/reward", "/venv/site-packages", "/driver-only")
    assert _actor_pythonpath({"PYTHONPATH": "/extra:/repo"}) == (
        "/extra",
        "/repo",
        "/reward",
        "/venv/site-packages",
        "/driver-only",
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_actor_pythonpath_omits_this_interpreters_stdlib_and_site_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    paths = sysconfig.get_paths()
    stdlib, purelib = os.path.abspath(paths["stdlib"]), os.path.abspath(paths["purelib"])
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(
        sys,
        "path",
        [os.getcwd(), stdlib, os.path.join(stdlib, "lib-dynload"), purelib, "/external/rewards/site-packages"],
    )

    assert _actor_pythonpath(None) == (os.getcwd(), "/external/rewards/site-packages")


ray = pytest.importorskip("ray")

from cosmos_framework.posttrain.roles.core import dispatch as registry  # noqa: E402
from cosmos_framework.posttrain.tests.helpers.ray_runtime import kill_ray_resources, module_ray_runtime  # noqa: E402
from cosmos_framework.posttrain.workers.grid import GridBackend, setup_grid, spawn_grid  # noqa: E402
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, WorkerGroup  # noqa: E402


@pytest.fixture(scope="module")
def ray_cluster() -> Iterator[None]:
    with module_ray_runtime(num_cpus=6):
        yield


def _pid_setup():
    import os

    class W:
        def whoami(self):
            return os.getpid()

        def echo(self, x):
            return x  # return the received arg unchanged

        def echo_kw(self, x=None):
            return x  # same as echo but received via keyword (exercises kwarg alignment)

        def train(self, x):
            return float(x)  # each actor returns the pid it received (as float)

    return {"w": W()}


def _body_names(host: Any) -> list[str]:
    return sorted(host._bodies)


def _raising_setup() -> dict[str, object]:
    raise RuntimeError("injected setup failure")


def _slow_setup() -> dict[str, object]:
    time.sleep(1.5)
    return {"w": object()}


@pytest.mark.L0
@pytest.mark.CPU
def test_setup_grid_reports_waiting_cells_and_hosts_while_setup_runs(
    ray_cluster: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long setup must be visible from the driver log: which cells are still building, and where."""
    import cosmos_framework.posttrain.workers.grid as grid_module
    from cosmos_framework.posttrain.utils.log import logger

    lines: list[str] = []
    monkeypatch.setattr(grid_module, "SETUP_PROGRESS_INTERVAL_S", 0.2)
    monkeypatch.setattr(logger, "info", lambda message, *args, **kwargs: lines.append(str(message)))
    grid = None
    try:
        grid = spawn_grid(
            _slow_setup,
            replicas=2,
            ranks=1,
            group_id="progress",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
            run_setup=False,
        )
        setup_grid(
            grid,
            _slow_setup,
            replicas=2,
            ranks=1,
            threshold=0,
            materialize_names=(),
            dist_scope="replica",
        )
        assert [ray.get(host.run.remote(_body_names, host)) for _, host in grid.values()] == [["w"], ["w"]]
        node_names = {node["NodeManagerHostname"] for node in ray.nodes()}
    finally:
        kill_ray_resources(grid)
    progress = [line for line in lines if line.startswith("setup progress group=progress ")]
    assert progress, lines
    first = progress[0]
    assert "done=0/2" in first
    waiting = first.split("waiting=", 1)[1].split()
    assert [cell.split("@")[0] for cell in waiting] == ["r0k0", "r1k0"]
    assert {cell.split("@")[1] for cell in waiting} <= node_names


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_can_defer_model_setup_until_after_transport_probe(ray_cluster: None) -> None:
    grid = None
    try:
        grid = spawn_grid(
            _pid_setup,
            replicas=1,
            ranks=1,
            group_id="deferred",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
            run_setup=False,
        )
        host = grid[(0, 0)][1]
        assert ray.get(host.run.remote(_body_names, host)) == []
        setup_grid(
            grid,
            _pid_setup,
            replicas=1,
            ranks=1,
            threshold=0,
            materialize_names=(),
            dist_scope="replica",
        )
        assert ray.get(host.run.remote(_body_names, host)) == ["w"]
    finally:
        kill_ray_resources(grid)


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_setup_failure_releases_actor_resources(ray_cluster: None) -> None:
    before = float(ray.available_resources().get("CPU", 0.0))
    with pytest.raises(Exception, match="injected setup failure"):
        spawn_grid(
            _raising_setup,
            replicas=1,
            ranks=1,
            group_id="rollback",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
        )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and float(ray.available_resources().get("CPU", 0.0)) < before:
        time.sleep(0.1)
    assert float(ray.available_resources().get("CPU", 0.0)) >= before


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_rejects_invalid_scope_before_spawning(monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.posttrain.workers.ray as ray_workers

    class _ForbiddenHost:
        @staticmethod
        def remote() -> object:
            pytest.fail("actor must not spawn")

    monkeypatch.setattr(ray_workers, "_Host", _ForbiddenHost)
    with pytest.raises(ValueError, match="dist_scope"):
        spawn_grid(
            _pid_setup,
            replicas=1,
            ranks=1,
            group_id="bad-scope",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
            dist_scope="invalid",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_actor_creation_failure_kills_partial_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.posttrain.workers.ray as ray_workers

    first_actor = object()

    class _FailingHost:
        calls: int = 0

        @classmethod
        def options(cls, **_kwargs: Any) -> type:
            return cls

        @classmethod
        def remote(cls, _pythonpath: tuple[str, ...]) -> object:
            cls.calls += 1
            if cls.calls == 2:
                raise RuntimeError("injected actor creation failure")
            return first_actor

    killed: list[object] = []
    monkeypatch.setattr(ray_workers, "_Host", _FailingHost)
    monkeypatch.setattr(ray, "kill", lambda actor, no_restart: killed.append(actor))
    with pytest.raises(RuntimeError, match="injected actor creation failure"):
        spawn_grid(
            _pid_setup,
            replicas=1,
            ranks=3,
            group_id="partial",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
            run_setup=False,
        )
    assert killed == [first_actor]


class _RecordedCall:
    """One fake actor method: ``.remote()`` logs its name and returns ``result`` (or raises it)."""

    def __init__(self, log: list[str], name: str, result: Any = None) -> None:
        self._log = log
        self._name = name
        self._result = result

    def remote(self, *_args: Any, **_kwargs: Any) -> Any:
        self._log.append(self._name)
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result


def _recording_host_class(log: list[str], expose_results: list[Any]) -> type:
    class _RecordingHost:
        @classmethod
        def options(cls, **_kwargs: Any) -> type:
            return cls

        @staticmethod
        def remote(_pythonpath: tuple[str, ...]) -> Any:
            return SimpleNamespace(
                expose_peer_gpus=_RecordedCall(log, "expose", expose_results.pop(0)),
                rendezvous_endpoint=_RecordedCall(log, "rendezvous", ("127.0.0.1", 29500)),
                init_distributed=_RecordedCall(log, "init"),
            )

    return _RecordingHost


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_exposes_peer_gpus_before_anything_starts_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.posttrain.workers.ray as ray_workers

    log: list[str] = []
    monkeypatch.setattr(ray_workers, "_Host", _recording_host_class(log, ["0,1", "1,0"]))
    monkeypatch.setattr(ray, "get", lambda value: value)
    spawn_grid(
        _pid_setup,
        replicas=1,
        ranks=2,
        group_id="peers",
        gpu_request=0,
        threshold=0,
        materialize_names=(),
        init_dist=True,
        run_setup=False,
        expose_peer_gpus=True,
    )
    assert log == ["expose", "expose", "rendezvous", "init", "init"]


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_peer_gpu_failure_kills_the_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.posttrain.workers.ray as ray_workers

    log: list[str] = []
    killed: list[Any] = []
    monkeypatch.setattr(
        ray_workers, "_Host", _recording_host_class(log, ["0,1", RuntimeError("injected visibility failure")])
    )
    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(ray, "kill", lambda actor, no_restart: killed.append(actor))
    with pytest.raises(RuntimeError, match="injected visibility failure"):
        spawn_grid(
            _pid_setup,
            replicas=1,
            ranks=2,
            group_id="peers",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
            init_dist=True,
            run_setup=False,
            expose_peer_gpus=True,
        )
    assert log == ["expose", "expose"]
    assert len(killed) == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_hands_every_actor_the_filtered_path_in_its_runtime_env_and_constructor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.posttrain.workers.grid as grid_module
    import cosmos_framework.posttrain.workers.ray as ray_workers

    spawned: list[tuple[dict[str, Any], tuple[str, ...]]] = []

    class _CapturingHost:
        @classmethod
        def options(cls, **opts: Any) -> SimpleNamespace:
            def remote(pythonpath: tuple[str, ...]) -> object:
                spawned.append((opts, pythonpath))
                return object()

            return SimpleNamespace(remote=remote)

    monkeypatch.setattr(ray_workers, "_Host", _CapturingHost)
    monkeypatch.setattr(grid_module, "_interpreter_owned_roots", lambda: ("/py/lib", "/venv/site-packages"))
    monkeypatch.setenv("PYTHONPATH", "/repo:/rewards/site-packages")
    monkeypatch.setattr(sys, "path", ["/repo", "/py/lib", "/venv/site-packages", "/editable/src"])
    spawn_grid(
        _pid_setup,
        replicas=1,
        ranks=2,
        group_id="paths",
        gpu_request=0,
        threshold=0,
        materialize_names=(),
        run_setup=False,
        env_vars={"PYTHONPATH": "/extra", "LD_PRELOAD": "libfoo.so"},
    )

    expected = ("/extra", "/repo", "/rewards/site-packages", "/editable/src")
    assert [pythonpath for _opts, pythonpath in spawned] == [expected, expected]
    for opts, _pythonpath in spawned:
        assert opts["runtime_env"] == {"env_vars": {"PYTHONPATH": os.pathsep.join(expected), "LD_PRELOAD": "libfoo.so"}}


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_isolates_compiler_caches_per_actor(ray_cluster: None, tmp_path: Path) -> None:
    """Identical cache keys must land in different directories, even before role setup."""
    from cosmos_framework.posttrain.workers.ray import _isolate_compiler_caches

    def paths() -> tuple[Path, Path]:
        return Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]), Path(os.environ["TRITON_CACHE_DIR"])

    def probe(_host: Any) -> tuple[Path, Path, Path]:
        from torch._inductor.async_compile import AsyncCompile
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.runtime.cache_dir_utils import triton_cache_dir

        def write() -> tuple[Path, Path]:
            _, filename = PyCodeCache.write("def run(x): return x + 1\n")
            return Path(filename), Path(triton_cache_dir(0))

        filename, target = AsyncCompile.submit(write).result()
        inductor, triton = paths()
        assert target == triton
        assert filename.is_relative_to(inductor) and filename.is_file()
        return inductor, triton, filename

    root = tmp_path / "shared"
    env = {
        "TORCHINDUCTOR_CACHE_DIR": str(root),
        "TRITON_CACHE_DIR": str(root),
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "TORCH_WARM_POOL": "0",
    }
    driver = {key: os.getenv(key) for key in env}
    assert _isolate_compiler_caches() is None
    grids = []
    try:
        node = tmp_path / "posttrain-42"
        node.mkdir()
        for name in ("a/b", "a_b", "a_b", "node-cache"):
            actor_env = dict(env)
            if name == "node-cache":
                actor_env.update(POSTTRAIN_NODE_CACHE_ROOT=str(node), POSTTRAIN_CACHE_FS="ext4")
            grids.append(
                spawn_grid(
                    dict,
                    replicas=1,
                    ranks=1,
                    group_id=name,
                    gpu_request=0,
                    threshold=0,
                    materialize_names=(),
                    env_vars=actor_env,
                    run_setup=False,
                )
            )
        cells = [grid[(0, 0)] for grid in grids]
        before = ray.get([host.run.remote(probe, host) for _, host in cells])
        directories = [path for inductor, triton, _ in before for path in (inductor, triton)]
        assert all(path.parent == root and path.is_dir() for path in directories[:-2])
        assert all(path.parent.parent == node and path.is_dir() for path in directories[-2:])
        assert directories[-2].parent == directories[-1].parent
        assert len(set(directories)) == 2 * len(cells)
        ray.get([host.run_setup.remote(dict, store_id=sid) for sid, host in cells])
        ray.get([host.run_setup.remote(dict) for _, host in cells])
        assert ray.get([host.run.remote(probe, host) for _, host in cells]) == before
        assert {key: os.getenv(key) for key in env} == driver
    finally:
        kill_ray_resources(*grids)


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_fanout_identity_alignment_and_dp_reduce(ray_cluster: None):
    grid = None
    try:
        grid = spawn_grid(
            _pid_setup, replicas=2, ranks=2, group_id="g0", gpu_request=0, threshold=0, materialize_names=()
        )
        peers = {sid: host for sid, host in grid.values()}
        ray.get([host.set_peers.remote(peers) for _, host in grid.values()])
        gb = GridBackend(grid, shape=(2, 2))

        w = WorkerGroup("w", "test")
        w._bind_backend(gb)

        pids = w.whoami()  # CollectiveHandle: {(r,k): pid ref}
        echoed = w.echo(pids)  # each actor echoes its own aligned pid
        pid_grid = pids.all()
        echoed_grid = echoed.all()

        assert set(pid_grid) == {(0, 0), (0, 1), (1, 0), (1, 1)}  # fan-out to 4 actors
        assert len(set(pid_grid.values())) == 4  # 4 distinct processes
        assert echoed_grid == pid_grid  # identity alignment: each actor got its own pid

        loss = w.train(pids)  # dp reduce: rank-0 per replica, mean across replicas
        expected = (pid_grid[(0, 0)] + pid_grid[(1, 0)]) / 2
        assert loss.result() == pytest.approx(expected)
    finally:
        kill_ray_resources(grid)


def _dist_probe_setup():
    # Runs INSIDE each actor AFTER spawn_grid Pass 2 formed this replica's torch.distributed
    # group (per-replica: rank=k, world=ranks). It also does a REAL cross-rank collective
    # (barrier) in setup() — the exact shape that deadlocks if run_setup is dispatched serially
    # (rank 0 blocks in the barrier waiting for rank 1, whose run_setup is never dispatched).
    # Concurrent run_setup lets it complete (mirrors why vLLM external_launcher construction,
    # which runs collectives in setup, needs concurrency).
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    dist.barrier()

    class W:
        def dist_info(self):
            return (rank, world)

    return {"w": W()}


def _grid_dist_probe_setup() -> dict[str, object]:
    """Report the default process group created for a grid-scoped CPU colocation."""
    import torch.distributed as dist

    class W:
        @staticmethod
        def dist_info() -> tuple[int, int]:
            return dist.get_rank(), dist.get_world_size()

    return {"w": W()}


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_per_replica_rendezvous_and_concurrent_setup(ray_cluster: None):
    # Two replicas × 2 ranks, rendezvous forced on (gloo) on CPU. Each replica must form its OWN
    # world of size 2 (rank=k) — NOT one flat world of 4 — proving per-replica rendezvous; the
    # barrier inside setup proves run_setup runs concurrently across a replica's ranks.
    pytest.importorskip("torch")
    grid = None
    try:
        grid = spawn_grid(
            _dist_probe_setup,
            replicas=2,
            ranks=2,
            group_id="g0",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
            init_dist=True,  # force per-replica rendezvous on CPU; GPU meshes get it by default
            dist_backend="gloo",  # hermetic: don't auto-pick nccl on a GPU host
        )
        peers = {sid: host for sid, host in grid.values()}
        ray.get([h.set_peers.remote(peers) for _, h in grid.values()])
        gb = GridBackend(grid, shape=(2, 2))
        w = WorkerGroup("w", "test")
        w._bind_backend(gb)

        info = w.dist_info().all()  # {(r,k): (rank, world)}
        assert {rk: v[1] for rk, v in info.items()} == {
            (0, 0): 2,
            (0, 1): 2,
            (1, 0): 2,
            (1, 1): 2,
        }  # world==ranks, not 4
        assert {info[(0, 0)][0], info[(0, 1)][0]} == {0, 1}  # replica 0 ranks 0,1
        assert {info[(1, 0)][0], info[(1, 1)][0]} == {0, 1}  # replica 1 ranks 0,1 (independent world)
    finally:
        kill_ray_resources(grid)


@pytest.mark.L0
@pytest.mark.CPU
def test_spawn_grid_grid_scope_defaults_to_one_gloo_world_on_cpu(ray_cluster: None) -> None:
    """The retained lower-level grid scope forms one generic R*K Gloo world."""
    pytest.importorskip("torch")
    grid = None
    try:
        grid = spawn_grid(
            _grid_dist_probe_setup,
            replicas=2,
            ranks=1,
            group_id="grid_cpu",
            gpu_request=0,
            threshold=0,
            materialize_names=(),
            dist_scope="grid",
        )
        peers = {sid: host for sid, host in grid.values()}
        ray.get([host.set_peers.remote(peers) for _, host in grid.values()])
        backend = GridBackend(grid, shape=(2, 1), dp_reduce_op="identical")
        worker = WorkerGroup("w", "test")
        worker._bind_backend(backend)

        assert worker.dist_info().all() == {(0, 0): (0, 2), (1, 0): (1, 2)}
    finally:
        kill_ray_resources(grid)


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_kwarg_alignment(ray_cluster: None):
    # A CollectiveHandle passed as a KEYWORD arg must be dp_aligned just like a positional one.
    grid = None
    try:
        grid = spawn_grid(
            _pid_setup, replicas=2, ranks=2, group_id="gkw", gpu_request=0, threshold=0, materialize_names=()
        )
        ray.get([host.set_peers.remote({sid: host for sid, host in grid.values()}) for _, host in grid.values()])
        gb = GridBackend(grid, shape=(2, 2))
        w = WorkerGroup("w", "test")
        w._bind_backend(gb)

        pids = w.whoami()
        echoed_kw = w.echo_kw(x=pids)  # kwarg path
        assert echoed_kw.all() == pids.all()  # each actor got its own aligned pid via the kwarg
    finally:
        kill_ray_resources(grid)


from cosmos_framework.posttrain.workers.worker_group import scatter  # noqa: E402


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_scatter_distributes_per_cell(ray_cluster: None):
    """A ``scatter(seq)`` arg gives consumer cell (r, 0) its element ``seq[r]`` instead
    of broadcasting the whole sequence."""
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
    from cosmos_framework.posttrain.roles.core import factory as roles

    def setup():
        class W:
            def echo(self, item):
                return item

        return {"w": W()}

    w = None
    try:
        w = roles.env("w", replicas=3, ranks=1)
        bind_device_groups([DeviceGroup((ActorGroup((w,), setup),), device="cpu")], backend="ray")
        got = w.echo(scatter(["a", "b", "c"])).all()
        assert got == {(0, 0): "a", (1, 0): "b", (2, 0): "c"}
        # length mismatch fails loud
        with pytest.raises(ValueError):
            w.echo(scatter(["only-one"])).all()
    finally:
        kill_ray_resources(w)


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_peer_wg_client_identity_alignment(ray_cluster: None):
    """Passing a peer ``WorkerGroup`` as a method arg injects a ``PeerClient`` bound to
    the dp-aligned producer cell: consumer cell r reaches producer cell r."""
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
    from cosmos_framework.posttrain.roles.core import factory as roles

    def setup_prod():
        import os

        class P:
            def whoami(self):
                return os.getpid()

        return {"prod": P()}

    def setup_cons():
        class C:
            def ask(self, peer):
                return peer.whoami()  # calls the injected Ray-free peer client

        return {"cons": C()}

    prod = cons = None
    try:
        prod = roles.rollout("prod", replicas=2, ranks=1)
        cons = roles.env("cons", replicas=2, ranks=1)
        bind_device_groups(
            [DeviceGroup((ActorGroup((prod,), setup_prod), ActorGroup((cons,), setup_cons)), device="cpu")],
            backend="ray",
        )
        prod_pids = prod.whoami().all()  # {(r,0): producer pid}
        via_peer = cons.ask(prod).all()  # {(r,0): pid the consumer reached via its peer client}
        assert via_peer == prod_pids  # identity alignment: cell r -> cell r
        assert len(set(prod_pids.values())) == 2  # two distinct producer processes
    finally:
        kill_ray_resources(prod, cons)


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_driver_dispatch_shape_scatter_peer_and_as_completed(ray_cluster: None):
    """The eval driver's exact dispatch on toy bodies: ``sim.run(scatter(bins),
    policy=policy_wg)`` — each sim cell gets its bin AND a peer client to policy cell r —
    drained via ``Handle.as_completed()``."""
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
    from cosmos_framework.posttrain.roles.core import factory as roles

    def setup_policy():
        class P:
            def infer(self, x):
                return x * 10

        return {"policy": P()}

    def setup_sim():
        class S:
            def run(self, item, policy):  # policy is the injected peer client
                return {"item": item, "via_policy": policy.infer(item)}

        return {"env": S()}

    pol = sim = None
    try:
        pol = roles.rollout("policy", replicas=3, ranks=1)
        sim = roles.env("env", replicas=3, ranks=1)
        bind_device_groups(
            [DeviceGroup((ActorGroup((pol,), setup_policy), ActorGroup((sim,), setup_sim)), device="cpu")],
            backend="ray",
        )
        # placement introspection through the WG (no reaching into _backend)
        assert set(sim.hosts()) == {(0, 0), (1, 0), (2, 0)}
        assert set(pol.gpus()) == {(0, 0), (1, 0), (2, 0)}
        got = dict(sim.run(scatter([1, 2, 3]), policy=pol).as_completed())
        assert got == {
            (0, 0): {"item": 1, "via_policy": 10},
            (1, 0): {"item": 2, "via_policy": 20},
            (2, 0): {"item": 3, "via_policy": 30},
        }
    finally:
        kill_ray_resources(pol, sim)


@pytest.mark.L0
@pytest.mark.CPU
def test_handle_as_completed_surfaces_per_cell_error(ray_cluster: None):
    """A cell whose body raises yields the Exception as its value — one failure never
    aborts the drain (the driver records it as a colocate error)."""
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
    from cosmos_framework.posttrain.roles.core import factory as roles

    def setup():
        class W:
            def run(self, x):
                if x == "boom":
                    raise RuntimeError("kaboom")
                return x

        return {"w": W()}

    w = None
    try:
        w = roles.env("w", replicas=2, ranks=1)
        bind_device_groups([DeviceGroup((ActorGroup((w,), setup),), device="cpu")], backend="ray")
        got = dict(w.run(scatter(["ok", "boom"])).as_completed())
        assert got[(0, 0)] == "ok"
        assert isinstance(got[(1, 0)], Exception)
    finally:
        kill_ray_resources(w)


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_hosts_and_gpus_introspection(ray_cluster: None):
    """Placement introspection is read from the backend, not from role bodies."""
    grid = None
    try:
        grid = spawn_grid(
            _pid_setup, replicas=2, ranks=1, group_id="g0", gpu_request=0, threshold=0, materialize_names=()
        )
        peers = {sid: host for sid, host in grid.values()}
        ray.get([host.set_peers.remote(peers) for _, host in grid.values()])
        gb = GridBackend(grid, shape=(2, 1))
        assert set(gb.hosts()) == {(0, 0), (1, 0)}
        assert set(gb.gpus()) == {(0, 0), (1, 0)}
        assert all(isinstance(ip, str) for ip in gb.hosts().values())
    finally:
        kill_ray_resources(grid)


@pytest.mark.L0
@pytest.mark.CPU
def test_train_and_ahead_share_addressable_metadata_slices(
    ray_cluster: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched

    leader = None
    try:
        # Replay rows may use an external package on the trainer's import path.
        (tmp_path / "external_replay_rows.py").write_text(
            "from types import SimpleNamespace\nclass Row(SimpleNamespace): pass\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        row_type = importlib.import_module("external_replay_rows").Row
        leader = _Host.remote((str(tmp_path),))
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
        # Two producers with interleaved IDs. Each rank gets two rows per microstep.
        items = [
            row_type(
                group_id="g",
                id=f"{i:02d}",
                transitions=[row_type(policy_info={"completion_boundary": {"full_sequence_token_count": i + 1}})],
            )
            for i in range(16)
        ]
        sources = [ray.put(items[j::2]) for j in (1, 0)]
        handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        get = ray.get
        fetched: list[object] = []

        def record_get(ref: object) -> object:
            fetched.append(ref)
            return get(ref)

        monkeypatch.setattr(ray, "get", record_get)
        slices_read = set()
        for balance in (False, True):
            fetched.clear()
            order = [*range(7, -1, -1), *range(15, 7, -1)] if balance else range(16)
            expected = [f"{i:02d}" for i in order]
            # Two ranks take two rows per microstep; balancing reverses every other rank block (snake).
            snake = [7, 6, 4, 5, 3, 2, 0, 1, 15, 14, 12, 13, 11, 10, 8, 9] if balance else range(16)
            expected_ranked = [f"{i:02d}" for i in snake]
            for method in ("compute_old_logprobs", "train"):
                for step in range(4):
                    for rank in range(2):
                        args, kw = grid._actor_args(
                            0,
                            rank,
                            (1, 2),
                            (handle,),
                            dict(
                                mini=step // 2,
                                micro=step % 2,
                                n_mini=2,
                                n_micro=2,
                                ahead_pass=True,
                                balance_train_samples=balance,
                            ),
                            kind="trainer",
                            method=method,
                        )
                        d = args[0]
                        assert kw == {} and d.readers == 2
                        rows = _resolve_dispatched(d, None, True, dp_rank=rank, dp_world=2)
                        assert [row.id for row in rows] == expected_ranked[step * 4 + rank : (step + 1) * 4 : 2]
            assert len(fetched) == 16 and len(set(fetched)) == 8 and set(fetched).isdisjoint(sources)
            assert slices_read.isdisjoint(fetched)
            slices_read.update(fetched)
            # The actor's model mesh is authoritative even if its layout differs from the placement hint.
            # With one DP rank there is no rank block to reverse, so the length order is unchanged.
            assert [row.id for row in _resolve_dispatched(d, None, True, dp_rank=0, dp_world=1)] == expected[12:]
        handle.release()
        assert not handle.partition_slices
    finally:
        kill_ray_resources(leader)


_TOY = "cosmos_framework.posttrain.tests.test_workers_grid"


def _toy_partition(items: list[int], *, dp_world: int, n_mini: int, n_micro: int) -> list[list[int]]:
    """Toy partition fn: descending items dealt round-robin over every (step, rank) slot."""
    ordered = sorted(items, reverse=True)
    n_slots = n_mini * n_micro * max(dp_world, 1)
    return [ordered[slot::n_slots] for slot in range(n_slots)]


def _toy_slots(*, n_mini: int, n_micro: int, mini: int, micro: int) -> int | None:
    """Toy slot count: eligible whenever there is more than one step."""
    return n_mini * n_micro if n_mini * n_micro > 1 else None


def _toy_step_slots(*, n_mini: int, n_micro: int, mini: int, micro: int) -> int:
    """Toy slot count that never opts out, so a single step yields one slot."""
    return n_mini * n_micro


def _toy_slot(*, mini: int, micro: int, n_micro: int, **_: Any) -> int:
    """Toy slot index of a ``(mini, micro)`` call."""
    return mini * n_micro + micro


def _toy_select(
    items: list[int],
    *,
    mini: int,
    micro: int,
    n_mini: int,
    n_micro: int,
    dp_rank: int,
    dp_world: int,
    ahead_pass: bool = False,
) -> list[int]:
    """Toy actor-side selector: one slot of ``_toy_partition``."""
    world = max(dp_world, 1)
    slots = _toy_partition(items, dp_world=world, n_mini=n_mini, n_micro=n_micro)
    return slots[(mini * n_micro + micro) * world + dp_rank]


def _toy_edge(slots: str = f"{_TOY}:_toy_slots") -> Any:
    from cosmos_framework.posttrain.workers.worker_group import Partition, Sharded

    return Sharded(
        reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
        select=f"{_TOY}:_toy_select",
        select_params=("mini", "micro", "n_mini", "n_micro", "ahead_pass"),
        partition=Partition(
            fn=f"{_TOY}:_toy_partition",
            slots=slots,
            slot=f"{_TOY}:_toy_slot",
            routing_params=("ahead_pass",),
        ),
    )


def _toy_dispatch(
    grid: GridBackend, handle: CollectiveHandle, rank: int, step: int, *, ahead_pass: bool = False
) -> Any:
    return grid._dispatch_from_spec(
        _toy_edge(),
        handle,
        0,
        (1, 2),
        consumer_k=rank,
        kind="toy",
        method="toy",
        param="batch",
        select_kw=dict(mini=step // 2, micro=step % 2, n_mini=2, n_micro=2, ahead_pass=ahead_pass),
    )


def _toy_grid() -> tuple[GridBackend, CollectiveHandle, list[int]]:
    from cosmos_framework.posttrain.workers.ray import _Host

    leader = _Host.remote(())
    grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
    items = list(range(16))
    sources = [ray.put(items[j::2]) for j in (1, 0)]
    handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
    return grid, handle, items


@pytest.mark.L0
@pytest.mark.CPU
def test_grid_partition_fast_path_is_selector_agnostic(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.ray import _resolve_dispatched

    grid = None
    try:
        grid, handle, items = _toy_grid()
        for step in range(4):
            for rank in range(2):
                d = _toy_dispatch(grid, handle, rank, step)
                assert d.rank_slice is not None and d.rank_slice[:2] == (rank, 2)
                rows = _resolve_dispatched(d, None, True, dp_rank=rank, dp_world=2)
                assert rows == _toy_select(
                    items, mini=step // 2, micro=step % 2, n_mini=2, n_micro=2, dp_rank=rank, dp_world=2
                )
        # One partition per batch: every (step, rank) call reads a slot of the same leader call.
        assert len(handle.partition_slices) == 1
        ((key, slices),) = handle.partition_slices.items()
        assert key[1] == f"{_TOY}:_toy_partition"
        assert dict(key[2]) == {"n_mini": 2, "n_micro": 2}
        assert len(slices) == 8
    finally:
        kill_ray_resources(grid)


@pytest.mark.L0
@pytest.mark.CPU
def test_ahead_pass_and_train_share_partition_slots(ray_cluster: None) -> None:
    grid = None
    try:
        grid, handle, _items = _toy_grid()
        ahead = _toy_dispatch(grid, handle, 1, 3, ahead_pass=True)
        train = _toy_dispatch(grid, handle, 1, 3, ahead_pass=False)
        assert ahead.readers == 2 * train.readers
        assert ahead.rank_slice == train.rank_slice
        assert len(handle.partition_slices) == 1
    finally:
        kill_ray_resources(grid)


@pytest.mark.L0
@pytest.mark.CPU
def test_mesh_mismatch_falls_back_to_full_selection(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.dispatch import select_chunk
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched

    leader = None
    try:
        leader = _Host.remote(())
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
        items = [SimpleNamespace(group_id="g", id=f"{i:02d}") for i in range(16)]
        sources = [ray.put(items[j::2]) for j in (1, 0)]
        handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        select_kw = dict(mini=1, micro=0, n_mini=2, n_micro=2, ahead_pass=False)
        # Placement predicts two DP ranks; the actor's model mesh says one.
        args, _ = grid._actor_args(0, 1, (1, 2), (handle,), select_kw, kind="trainer", method="train")
        d = args[0]
        assert d.rank_slice is not None and d.rank_slice[:2] == (1, 2)
        rows = _resolve_dispatched(d, None, True, dp_rank=0, dp_world=1)
        expected = select_chunk(items, dp_rank=0, dp_world=1, **select_kw)
        assert [row.id for row in rows] == [row.id for row in expected]
    finally:
        kill_ray_resources(leader)


@pytest.mark.L0
@pytest.mark.CPU
def test_release_drops_partition_slots(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.ray import _resolve_dispatched

    grid = None
    try:
        grid, handle, items = _toy_grid()
        before = _toy_dispatch(grid, handle, 0, 1)
        sources = [handle.ref_at(i, 0) for i in range(2)]
        assert len(handle.partition_slices) == 1
        handle.release()
        assert handle.partition_slices == {}
        # A new handle over the same producer refs partitions again rather than reusing released slots.
        again = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        after = _toy_dispatch(grid, again, 0, 1)
        assert len(again.partition_slices) == 1
        assert after.rank_slice is not None and before.rank_slice is not None
        assert after.rank_slice[2] != before.rank_slice[2]
        assert _resolve_dispatched(after, None, True, dp_rank=0, dp_world=2) == _toy_select(
            items, mini=0, micro=1, n_mini=2, n_micro=2, dp_rank=0, dp_world=2
        )
    finally:
        kill_ray_resources(grid)


@pytest.mark.L0
@pytest.mark.CPU
def test_single_slot_partition_keeps_actor_side_selection(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.ray import _resolve_dispatched

    grid = None
    try:
        grid, handle, items = _toy_grid()
        select_kw = dict(mini=0, micro=0, n_mini=1, n_micro=1, ahead_pass=False)
        d = grid._dispatch_from_spec(
            _toy_edge(slots=f"{_TOY}:_toy_step_slots"),
            handle,
            0,
            (1, 1),
            consumer_k=0,
            kind="toy",
            method="toy",
            param="batch",
            select_kw=select_kw,
        )
        # One slot at one rank has nothing to partition: no leader call, no rank slice.
        assert d.rank_slice is None
        assert handle.partition_slices == {}
        rows = _resolve_dispatched(d, None, True, dp_rank=0, dp_world=1)
        assert rows == _toy_select(items, dp_rank=0, dp_world=1, **select_kw)
    finally:
        kill_ray_resources(grid)


def _negated_concat(batches: list[list[int]]) -> list[int]:
    """Toy reducer whose result differs from ``concat_batches`` on the same producer batches."""
    return [-item for batch in batches for item in batch]


@pytest.mark.L0
@pytest.mark.CPU
def test_edges_with_different_reducers_do_not_share_partition_slots(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.ray import _resolve_dispatched
    from cosmos_framework.posttrain.workers.worker_group import Partition, Sharded

    grid = None
    try:
        grid, handle, items = _toy_grid()
        negated = Sharded(
            reduce=f"{_TOY}:_negated_concat",
            select=f"{_TOY}:_toy_select",
            select_params=("mini", "micro", "n_mini", "n_micro", "ahead_pass"),
            partition=Partition(
                fn=f"{_TOY}:_toy_partition",
                slots=f"{_TOY}:_toy_slots",
                slot=f"{_TOY}:_toy_slot",
                routing_params=("ahead_pass",),
            ),
        )
        select_kw = dict(mini=1, micro=0, n_mini=2, n_micro=2, ahead_pass=False)
        plain = _toy_dispatch(grid, handle, 1, 2)
        other = grid._dispatch_from_spec(
            negated, handle, 0, (1, 2), consumer_k=1, kind="toy", method="toy", param="batch", select_kw=select_kw
        )
        # Same refs, fn, kwargs and world: only the reducer differs, so each edge partitions its own batch.
        assert len(handle.partition_slices) == 2
        assert _resolve_dispatched(plain, None, True, dp_rank=1, dp_world=2) == _toy_select(
            items, dp_rank=1, dp_world=2, **select_kw
        )
        assert _resolve_dispatched(other, None, True, dp_rank=1, dp_world=2) == _toy_select(
            [-item for item in items], dp_rank=1, dp_world=2, **select_kw
        )
    finally:
        kill_ray_resources(grid)


def _toy_keep_partition(
    items: list[int], *, dp_world: int, n_mini: int, n_micro: int, keep: list[int]
) -> list[list[int]]:
    """Toy partition fn with an unhashable declared kwarg: ``_toy_partition`` of the kept items."""
    return _toy_partition([item for item in items if item in keep], dp_world=dp_world, n_mini=n_mini, n_micro=n_micro)


def _toy_keep_slots(*, n_mini: int, n_micro: int, **_: Any) -> int | None:
    """Toy slot count for ``_toy_keep_partition``: eligible whenever there is more than one step."""
    return n_mini * n_micro if n_mini * n_micro > 1 else None


def _toy_keep_select(
    items: list[int],
    *,
    mini: int,
    micro: int,
    n_mini: int,
    n_micro: int,
    dp_rank: int,
    dp_world: int,
    keep: list[int],
) -> list[int]:
    """Toy actor-side selector: one slot of ``_toy_keep_partition``."""
    world = max(dp_world, 1)
    slots = _toy_keep_partition(items, dp_world=world, n_mini=n_mini, n_micro=n_micro, keep=keep)
    return slots[(mini * n_micro + micro) * world + dp_rank]


@pytest.mark.L0
@pytest.mark.CPU
def test_unhashable_partition_kwargs_keep_actor_side_selection(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.ray import _resolve_dispatched
    from cosmos_framework.posttrain.workers.worker_group import Partition, Sharded

    grid = None
    try:
        grid, handle, items = _toy_grid()
        edge = Sharded(
            reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
            select=f"{_TOY}:_toy_keep_select",
            select_params=("mini", "micro", "n_mini", "n_micro", "keep"),
            partition=Partition(
                fn=f"{_TOY}:_toy_keep_partition", slots=f"{_TOY}:_toy_keep_slots", slot=f"{_TOY}:_toy_slot"
            ),
        )
        select_kw = dict(mini=0, micro=1, n_mini=2, n_micro=2, keep=[item for item in items if item % 2 == 0])
        d = grid._dispatch_from_spec(
            edge, handle, 0, (1, 2), consumer_k=0, kind="toy", method="toy", param="batch", select_kw=select_kw
        )
        # A list kwarg cannot key the per-batch cache, so the call keeps actor-side selection.
        assert d.rank_slice is None
        assert handle.partition_slices == {}
        assert _resolve_dispatched(d, None, True, dp_rank=0, dp_world=2) == _toy_keep_select(
            items, dp_rank=0, dp_world=2, **select_kw
        )
    finally:
        kill_ray_resources(grid)


def _balance_rows(tokens: list[int]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            id=f"t{i:03d}",
            group_id="g0000",
            transitions=[SimpleNamespace(recorded=SimpleNamespace(tokens=count))],
        )
        for i, count in enumerate(tokens)
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_balance_short_rank_gets_empty_slot(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.dispatch import select_chunk
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched

    leader = None
    try:
        leader = _Host.remote(())
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
        # Rank 0 plans three rows and rank 1 two, so rank 1's last micro-batch slot is empty.
        items = _balance_rows([5, 4, 3, 2, 1])
        sources = [ray.put(items[j::2]) for j in (1, 0)]
        handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        for micro in range(3):
            for rank in range(2):
                select_kw = dict(
                    mini=0, micro=micro, n_mini=1, n_micro=3, ahead_pass=False, shuffle=False, balance=True
                )
                args, _ = grid._actor_args(0, rank, (1, 2), (handle,), select_kw, kind="trainer", method="train")
                d = args[0]
                assert d.rank_slice is not None and d.rank_slice[:2] == (rank, 2)
                rows = _resolve_dispatched(d, None, True, dp_rank=rank, dp_world=2)
                expected = select_chunk(items, dp_rank=rank, dp_world=2, **select_kw)
                assert [row.id for row in rows] == [row.id for row in expected]
                assert (rows == []) == (rank == 1 and micro == 2)
        assert len(handle.partition_slices) == 1
    finally:
        kill_ray_resources(leader)


def _episode_rows(count: int, per_episode: int) -> list[SimpleNamespace]:
    """Single-group rows whose ``session`` makes every ``per_episode`` consecutive rows one episode."""
    return [SimpleNamespace(id=f"t{i:03d}", group_id="g0000", session=f"s{i // per_episode:03d}") for i in range(count)]


@pytest.mark.L0
@pytest.mark.CPU
def test_shuffle_fast_path_slot_equals_select_chunk_for_every_step_and_rank(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.dispatch import select_chunk
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched

    leader = None
    try:
        leader = _Host.remote(())
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
        # Eight equal two-row episodes: each of the two DP ranks owns four, i.e. eight rows per rank.
        items = _episode_rows(16, 2)
        sources = [ray.put(items[j::2]) for j in (1, 0)]
        handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        for mini in range(2):
            for micro in range(2):
                for rank in range(2):
                    select_kw = dict(
                        mini=mini, micro=micro, n_mini=2, n_micro=2, ahead_pass=False, shuffle=True, balance=False
                    )
                    args, _ = grid._actor_args(0, rank, (1, 2), (handle,), select_kw, kind="trainer", method="train")
                    d = args[0]
                    assert d.rank_slice is not None and d.rank_slice[:2] == (rank, 2)
                    rows = _resolve_dispatched(d, None, True, dp_rank=rank, dp_world=2)
                    expected = select_chunk(items, dp_rank=rank, dp_world=2, **select_kw)
                    assert [row.id for row in rows] == [row.id for row in expected]
        # One leader partition serves every (mini, micro, rank) call.
        assert len(handle.partition_slices) == 1
    finally:
        kill_ray_resources(leader)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("train_order", ["lpt", "episode_shuffle"])
def test_train_order_fast_path_slot_equals_select_chunk(ray_cluster: None, train_order: str) -> None:
    from cosmos_framework.posttrain.workers.dispatch import select_chunk
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched

    leader = None
    try:
        leader = _Host.remote(())
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
        if train_order == "lpt":
            # Rank 0 plans three rows and rank 1 two, so rank 1's last micro-batch slot is empty.
            items, n_mini, n_micro = _balance_rows([5, 4, 3, 2, 1]), 1, 3
        else:
            # Eight equal two-row episodes: each of the two DP ranks owns four, i.e. eight rows per rank.
            items, n_mini, n_micro = _episode_rows(16, 2), 2, 2
        sources = [ray.put(items[j::2]) for j in (1, 0)]
        handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        for mini in range(n_mini):
            for micro in range(n_micro):
                for rank in range(2):
                    select_kw = dict(
                        mini=mini,
                        micro=micro,
                        n_mini=n_mini,
                        n_micro=n_micro,
                        ahead_pass=False,
                        train_order=train_order,
                    )
                    args, _ = grid._actor_args(0, rank, (1, 2), (handle,), select_kw, kind="trainer", method="train")
                    d = args[0]
                    assert d.rank_slice is not None and d.rank_slice[:2] == (rank, 2)
                    rows = _resolve_dispatched(d, None, True, dp_rank=rank, dp_world=2)
                    expected = select_chunk(items, dp_rank=rank, dp_world=2, **select_kw)
                    assert [row.id for row in rows] == [row.id for row in expected]
        # One leader partition serves every (mini, micro, rank) call.
        assert len(handle.partition_slices) == 1
    finally:
        kill_ray_resources(leader)


@pytest.mark.L0
@pytest.mark.CPU
def test_lpt_token_budget_fast_path_slot_equals_select_chunk(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.dispatch import select_chunk
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched

    leader = None
    try:
        leader = _Host.remote(())
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
        # Four (micro, rank) bins over three rows: the two heaviest rows share microstep 0, and the
        # lightest seeds microstep 1 on rank 1 (snake order), leaving (micro 1, rank 0) empty.
        items = _balance_rows([20, 3, 2])
        sources = [ray.put(items[j::2]) for j in (1, 0)]
        handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        for method, ahead_pass in (("compute_old_logprobs", True), ("train", False)):
            for micro in range(2):
                for rank in range(2):
                    select_kw = dict(
                        mini=0,
                        micro=micro,
                        n_mini=1,
                        n_micro=2,
                        ahead_pass=ahead_pass,
                        train_order="lpt_token_budget",
                        train_token_budget=32,
                        expected_rows=3,
                    )
                    args, _ = grid._actor_args(0, rank, (1, 2), (handle,), select_kw, kind="trainer", method=method)
                    d = args[0]
                    assert d.rank_slice is not None and d.rank_slice[:2] == (rank, 2)
                    rows = _resolve_dispatched(d, None, True, dp_rank=rank, dp_world=2)
                    expected = select_chunk(items, dp_rank=rank, dp_world=2, **select_kw)
                    assert [row.id for row in rows] == [row.id for row in expected]
                    assert (rows == []) == (micro == 1 and rank == 0)
        # The ahead pass and the train pass read one leader partition, keyed on the token budget
        # and the configured row count.
        assert len(handle.partition_slices) == 1
        ((key, _slices),) = handle.partition_slices.items()
        assert dict(key[2])["train_token_budget"] == 32
        assert dict(key[2])["expected_rows"] == 3
    finally:
        kill_ray_resources(leader)


@pytest.mark.L0
@pytest.mark.CPU
def test_leader_partition_failure_surfaces_the_original_value_error(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.dispatch import select_chunk
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched

    leader = None
    try:
        leader = _Host.remote(())
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 1))
        # Episodes of unequal size cannot be split evenly across DP ranks under ``shuffle``.
        items = _episode_rows(6, 2)[:5]
        sources = [ray.put(items[j::2]) for j in (1, 0)]
        handle = CollectiveHandle({(i, 0): ref for i, ref in enumerate(sources)}, (2, 1), getter=ray.get)
        select_kw = dict(mini=0, micro=0, n_mini=2, n_micro=2, ahead_pass=False, shuffle=True, balance=False)
        with pytest.raises(ValueError, match="units must be equal-sized") as expected:
            select_chunk(items, dp_rank=0, dp_world=2, **select_kw)
        args, _ = grid._actor_args(0, 0, (1, 2), (handle,), select_kw, kind="trainer", method="train")
        d = args[0]
        assert d.rank_slice is not None
        # The leader's partition raises; the consumer gets the same message through the Ray result.
        with pytest.raises(ValueError, match="units must be equal-sized") as raised:
            _resolve_dispatched(d, None, True, dp_rank=0, dp_world=2)
        assert str(expected.value.args[0]) in str(raised.value)
    finally:
        kill_ray_resources(leader)


def _toy_whole_partition(items: list[int], *, dp_world: int) -> list[list[int]]:
    """Toy partition fn without selection kwargs: one slot per DP rank of the whole batch."""
    return _toy_partition(items, dp_world=dp_world, n_mini=1, n_micro=1)


def _toy_whole_slots(**_: Any) -> int:
    """Toy slot count for a selection that takes no kwargs: one slot per rank."""
    return 1


def _toy_whole_slot(**_: Any) -> int:
    """Toy slot index for a selection that takes no kwargs: the only slot."""
    return 0


def _toy_whole_select(items: list[int], *, dp_rank: int, dp_world: int) -> list[int]:
    """Toy actor-side selector: rank ``dp_rank``'s slot of ``_toy_whole_partition``."""
    return _toy_whole_partition(items, dp_world=max(dp_world, 1))[dp_rank]


@pytest.mark.L0
@pytest.mark.CPU
def test_partition_without_select_params_takes_the_leader_partition(ray_cluster: None) -> None:
    from cosmos_framework.posttrain.workers.ray import _resolve_dispatched
    from cosmos_framework.posttrain.workers.worker_group import Partition, Sharded, take_control_kwargs

    grid = None
    try:
        grid, handle, items = _toy_grid()
        edge = Sharded(
            reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
            select=f"{_TOY}:_toy_whole_select",
            partition=Partition(
                fn=f"{_TOY}:_toy_whole_partition", slots=f"{_TOY}:_toy_whole_slots", slot=f"{_TOY}:_toy_whole_slot"
            ),
        )
        # A spec without select_params selects on every call, with no selection kwargs to pass.
        body_kw, select_kw = take_control_kwargs(edge, {"other": 1})
        assert body_kw == {"other": 1} and select_kw == {}
        for rank in range(2):
            d = grid._dispatch_from_spec(
                edge, handle, 0, (1, 2), consumer_k=rank, kind="toy", method="toy", param="batch", select_kw=select_kw
            )
            # Empty selection kwargs still take the leader partition rather than actor-side selection.
            assert d.rank_slice is not None and d.rank_slice[:2] == (rank, 2)
            assert _resolve_dispatched(d, None, True, dp_rank=rank, dp_world=2) == _toy_whole_select(
                items, dp_rank=rank, dp_world=2
            )
        assert len(handle.partition_slices) == 1
    finally:
        kill_ray_resources(grid)


class _FakeInvoke:
    """``invoke.remote`` stand-in recording ``(cell, name, method, args, kw)`` and returning a sentinel."""

    def __init__(self, cell: tuple[int, int], log: list[tuple[Any, ...]]) -> None:
        self.cell = cell
        self.log = log

    def remote(self, name: str, method: str, args: tuple, kw: dict, **_: Any) -> tuple[str, tuple[int, int], str]:
        self.log.append((self.cell, name, method, args, kw))
        return ("ref", self.cell, method)


class _FakeHost:
    """Fake grid actor: only ``invoke`` is exercised by ``submit``/``_submit_replica``."""

    def __init__(self, cell: tuple[int, int], log: list[tuple[Any, ...]]) -> None:
        self.invoke = _FakeInvoke(cell, log)


def _fake_grid(log: list[tuple[Any, ...]], shape: tuple[int, int] = (2, 2)) -> GridBackend:
    cells = {(r, k): ("sid", _FakeHost((r, k), log)) for r in range(shape[0]) for k in range(shape[1])}
    return GridBackend(cells, shape=shape)


# (lanes.shape, returned handle) per ``_toy_place`` call.
_PLACED: list[tuple[tuple[int, int], Any]] = []


def _toy_place(lanes: Any, items: list[int], *, spread: int, **kw: Any) -> Any:
    """Toy placement realizer: one ``run_lane`` per replica when ``spread`` is truthy, else decline."""
    placed = None
    if spread:
        placed = CollectiveHandle(
            {(r, 0): lanes.submit(r, "run_lane", items, r)[0] for r in range(lanes.shape[0])}, (lanes.shape[0], 1)
        )
    _PLACED.append((lanes.shape, placed))
    return placed


def _toy_place_list(lanes: Any, items: list[int], *, spread: int, **kw: Any) -> Any:
    """Toy realizer returning neither ``None`` nor a ``Handle``."""
    return []


def _register_toy_placement(monkeypatch: pytest.MonkeyPatch, realize: str = f"{_TOY}:_toy_place") -> None:
    from cosmos_framework.posttrain.workers.worker_group import Placement, Sharded

    monkeypatch.setitem(
        registry.DISPATCH, ("toy", "run", "items"), Sharded(placement=Placement(realize=realize, params=("spread",)))
    )
    monkeypatch.setitem(registry._SIGNATURES, ("toy", "run"), ("items",))


def _count_resolutions(monkeypatch: pytest.MonkeyPatch, ref: str) -> list[str]:
    calls: list[str] = []
    resolve = registry.resolve_fn

    def counting(target: str) -> Any:
        if target == ref:
            calls.append(target)
        return resolve(target)

    monkeypatch.setattr(registry, "resolve_fn", counting)
    return calls


@pytest.mark.L0
@pytest.mark.CPU
def test_declared_placement_realizes_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_toy_placement(monkeypatch)
    _PLACED.clear()
    log: list[tuple[Any, ...]] = []
    grid = _fake_grid(log)

    handle = grid.submit("w", None, "run", ([1, 2],), {"group": 2, "spread": 1}, kind="toy")

    assert _PLACED == [((2, 2), handle)] and handle.shape == (2, 1)
    assert [handle.ref_at(r, 0) for r in range(2)] == [("ref", (0, 0), "run_lane"), ("ref", (1, 0), "run_lane")]
    assert log == [((r, k), "w", "run_lane", ([1, 2], r), {}) for r in range(2) for k in range(2)]


@pytest.mark.L0
@pytest.mark.CPU
def test_declared_placement_kwargs_never_reach_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_toy_placement(monkeypatch)
    _PLACED.clear()
    log: list[tuple[Any, ...]] = []
    grid = _fake_grid(log)

    handle = grid.submit("w", None, "run", ([1, 2],), {"group": 2, "spread": 0}, kind="toy")

    assert _PLACED == [((2, 2), None)]  # the realizer ran and declined
    assert isinstance(handle, CollectiveHandle) and handle.shape == (2, 2)
    assert log == [((r, k), "w", "run", ([1, 2],), {"group": 2}) for r in range(2) for k in range(2)]


@pytest.mark.L0
@pytest.mark.CPU
def test_absent_placement_kwargs_skip_the_realizer(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.workers.worker_group import Sharded

    # Reference: the same call against an edge that declares no placement.
    monkeypatch.setitem(registry.DISPATCH, ("toy", "run", "items"), Sharded())
    monkeypatch.setitem(registry._SIGNATURES, ("toy", "run"), ("items",))
    reference: list[tuple[Any, ...]] = []
    _fake_grid(reference).submit("w", None, "run", ([1, 2],), {"group": 2}, kind="toy")

    _register_toy_placement(monkeypatch)
    calls = _count_resolutions(monkeypatch, f"{_TOY}:_toy_place")
    log: list[tuple[Any, ...]] = []
    _fake_grid(log).submit("w", None, "run", ([1, 2],), {"group": 2}, kind="toy")

    assert calls == []
    assert log == reference
    assert log == [((r, k), "w", "run", ([1, 2],), {"group": 2}) for r in range(2) for k in range(2)]


@pytest.mark.L0
@pytest.mark.CPU
def test_submit_replica_rejects_unknown_replica() -> None:
    grid = _fake_grid([])
    with pytest.raises(IndexError, match="outside w mesh"):
        grid._submit_replica("w", 2, "m", ())


@pytest.mark.L0
@pytest.mark.CPU
def test_placement_realizer_must_return_a_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_toy_placement(monkeypatch, realize=f"{_TOY}:_toy_place_list")
    log: list[tuple[Any, ...]] = []
    with pytest.raises(TypeError, match="must return a Handle or None, got list"):
        _fake_grid(log).submit("w", None, "run", ([1, 2],), {"group": 2, "spread": 1}, kind="toy")
    assert log == []


@pytest.mark.L0
@pytest.mark.CPU
def test_explicit_rank_aligned_marker_overrides_the_generate_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.workers.worker_group import RankAligned

    # The call-site marker outranks the registry (precedence tier (a)), placement included: the
    # spread realizer never runs, its kwargs are stripped, and every lane gets its exact-rank ref.
    calls = _count_resolutions(monkeypatch, "cosmos_framework.posttrain.workers.sample_placement:generate_spread")
    log: list[tuple[Any, ...]] = []
    prompts = CollectiveHandle({(r, k): f"prompts-{r}{k}" for r in range(2) for k in range(2)}, (2, 2))

    handle = _fake_grid(log).submit(
        "rollout",
        None,
        "generate",
        (RankAligned(prompts),),
        {"group": 4, "chunk_size": 2, "version": 0},
        kind="rollout",
    )

    assert calls == []
    assert isinstance(handle, CollectiveHandle) and handle.shape == (2, 2)
    assert log == [
        ((r, k), "rollout", "generate", (f"prompts-{r}{k}",), {"group": 4}) for r in range(2) for k in range(2)
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_explicit_scatter_marker_overrides_a_declared_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_toy_placement(monkeypatch)
    _PLACED.clear()
    log: list[tuple[Any, ...]] = []

    handle = _fake_grid(log).submit("w", None, "run", (scatter([[1], [2]]),), {"group": 2, "spread": 1}, kind="toy")

    assert _PLACED == []
    assert isinstance(handle, CollectiveHandle) and handle.shape == (2, 2)
    assert log == [((r, k), "w", "run", ([r + 1],), {"group": 2}) for r in range(2) for k in range(2)]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ranks", [1, 2])
def test_bound_trainer_skips_unused_slices_without_a_distributed_mesh(ray_cluster: None, ranks: int) -> None:
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
    from cosmos_framework.posttrain.roles.core import factory as roles

    class Policy:
        def compute_old_logprobs(self, batch: list[Any]) -> list[str]:
            return [row.id for row in batch]

    policy = None
    try:
        policy = roles.trainer("policy", replicas=1, ranks=ranks)
        bind_device_groups(
            [DeviceGroup((ActorGroup((policy,), lambda: {"policy": Policy()}),), device="cpu")], backend="ray"
        )
        items = [SimpleNamespace(group_id="g", id=str(i)) for i in range(4)]
        batch = CollectiveHandle({(0, 0): ray.put(items)}, (1, 1), getter=ray.get)
        for micro in range(2):
            result = policy.compute_old_logprobs(batch, mini=0, micro=micro, n_mini=1, n_micro=2, ahead_pass=True)
            assert isinstance(result, CollectiveHandle)
            # A CPU actor without a process group has one DP coordinate and selects the whole microbatch.
            assert result.all() == {(0, k): [row.id for row in items[2 * micro : 2 * micro + 2]] for k in range(ranks)}
        assert bool(batch.partition_slices) == (ranks == 1)
    finally:
        kill_ray_resources(policy)


@pytest.mark.L0
@pytest.mark.CPU
def test_train_window_leaves_declared_placement_to_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.workers.worker_group import Placement, Sharded

    monkeypatch.setitem(
        registry.DISPATCH,
        ("trainer", "train", "batch"),
        Sharded(placement=Placement(realize=f"{_TOY}:_toy_place", params=("spread",))),
    )
    log: list[tuple[Any, ...]] = []
    backend = _fake_grid(log, shape=(1, 1))
    backend.dp_reduce_op = "identical"
    group = WorkerGroup("policy", "trainer")
    group._bind_backend(backend)
    batch = [1, 2]
    assert group.try_train_window(batch, 0, {"n_micro": 2, "spread": 1}) is None
    assert not log
    result = group.train(batch, spread=1)
    assert isinstance(result, CollectiveHandle)
    assert log == [((0, 0), "policy", "run_lane", (batch, 0), {})]


@pytest.mark.L1
@pytest.mark.CPU
def test_train_window_routes_microsteps_and_stops_every_rank_on_skip(ray_cluster: None) -> None:
    def setup() -> dict[str, Any]:
        class Policy:
            def __init__(self) -> None:
                self.ids: list[int] = []

            def train(self, batch: list[Any]) -> dict[str, Any]:
                (row,) = batch
                self.ids.append(int(row.id))
                return {"id": row.id, "optim/update_outcome": "skipped" if len(self.ids) == 5 else "ok"}

            def seen(self) -> list[int]:
                return self.ids

        return {"policy": Policy()}

    grid = None
    try:
        grid = spawn_grid(
            setup,
            replicas=1,
            ranks=2,
            group_id="window",
            gpu_request=0,
            threshold=0,
            materialize_names=("policy",),
            init_dist=True,
            dist_backend="gloo",
        )
        policy = WorkerGroup("policy", "trainer", ranks=2)
        policy._bind_backend(GridBackend(grid, shape=(1, 2), dp_reduce_op="identical"))
        rows = [SimpleNamespace(id=f"{i:02}", group_id="g") for i in reversed(range(12))]
        batch = CollectiveHandle({(0, 0): ray.put(rows)}, (1, 1), getter=ray.get)
        for mini, expected in enumerate(([0, 2, 4], [6, 8])):
            reports = policy.try_train_window(batch, mini, {"n_mini": 2, "n_micro": 3})
            assert reports is not None
            assert [int(report["id"]) for report in reports] == expected
        seen = policy.seen()
        assert isinstance(seen, CollectiveHandle)
        assert seen.all() == {(0, 0): [0, 2, 4, 6, 8], (0, 1): [1, 3, 5, 7, 9]}
    finally:
        kill_ray_resources(grid)


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.parametrize("cp", [1, 2])
def test_token_plan_stays_on_leader_and_cp_lanes_share_slices(
    ray_cluster: None, monkeypatch: pytest.MonkeyPatch, cp: int
) -> None:
    import numpy as np

    from cosmos_framework.posttrain.comm.bulk import BulkStore
    from cosmos_framework.posttrain.comm.transfer.movers import LocalStoreMover
    from cosmos_framework.posttrain.schema import ObsBundle, Trajectory, Transition
    from cosmos_framework.posttrain.workers.ray import _Host, _resolve_dispatched
    from cosmos_framework.posttrain.workers.token_batching import TokenBatchDescriptor, token_batch_plan

    leader = None
    producers = None
    try:
        leader = _Host.remote(())
        producers = {(i, 0): _Host.remote(()) for i in range(2)}
        grid = GridBackend({(0, 0): ("sid0", leader)}, shape=(1, 2 * cp), wg_context_parallel={"policy": cp})
        store = BulkStore()
        rows = [
            Trajectory(
                id=f"{i:02d}",
                group_id="g",
                transitions=[
                    Transition(
                        obs=ObsBundle(),
                        action=store.put(np.array([i])),  # [1]
                        policy_info={"completion_boundary": {"full_sequence_token_count": length}},
                    )
                ],
            )
            for i, length in enumerate([2] * 5 + [31] * 5)
        ]
        handle = CollectiveHandle(
            {(i, 0): ray.put(rows[i::2]) for i in range(2)}, (2, 1), getter=ray.get, source_actors=producers
        )
        get = ray.get
        receipts: list[Any] = []

        def record_get(ref: Any) -> Any:
            value = get(ref)
            receipts.append(value)
            return value

        monkeypatch.setattr(ray, "get", record_get)
        counts = grid.plan_token_batches("policy", handle, 2, 32, dispatch_profile="grpo_token_packing")
        assert counts == (1, 3)
        assert grid.plan_token_batches("policy", handle, 2, 32, dispatch_profile="grpo_token_packing") == counts
        assert receipts == [counts]  # No trajectory metadata returns to the controller.
        monkeypatch.setattr(ray, "get", get)
        expected = token_batch_plan(rows, 2, 2, 32)
        refs: dict[tuple[int, int, int], Any] = {}
        for method in ("compute_old_logprobs", "train"):
            for mini, count in enumerate(counts):
                for micro in range(count):
                    for rank in range(2 * cp):
                        args, kw = grid._actor_args(
                            0,
                            rank,
                            (1, 2 * cp),
                            (handle,),
                            dict(
                                mini=mini,
                                micro=micro,
                                n_mini=2,
                                n_micro=count,
                                train_token_budget=32,
                                packing_micro_counts=counts,
                                ahead_pass=True,
                            ),
                            kind="trainer",
                            method=method,
                            consumer_context_parallel=cp,
                            dispatch_profile="grpo_token_packing",
                        )
                        dispatched = args[0]
                        assert kw == {} and dispatched.readers == 2 * cp
                        lane, world, ref = dispatched.rank_slice
                        assert (lane, world) == (rank // cp, 2)
                        descriptors = get(ref)
                        assert all(isinstance(row, TokenBatchDescriptor) for row in descriptors)
                        assert [row.id for row in descriptors] == [row.id for row in expected[mini][micro][lane]]
                        fetched = _resolve_dispatched(dispatched, LocalStoreMover(), True, dp_rank=lane, dp_world=world)
                        assert [row.id for row in fetched] == [row.id for row in expected[mini][micro][lane]]
                        assert [row.transitions[0].action.item() for row in fetched] == [int(row.id) for row in fetched]
                        key = (mini, micro, lane)
                        assert refs.setdefault(key, ref) == ref
        assert receipts == [counts]
        assert len(handle.partition_slices) == 1
        assert len(store) == 0  # Both CP lanes and both passes consumed every bulk reader exactly once.
        handle.release()
        assert not handle.partition_slices and not handle.train_micro_counts and not handle.source_actors

        # A producer's malformed length must fail planning before any trainer enters collectives.
        invalid = Trajectory(id="invalid", transitions=[Transition(obs=ObsBundle())])
        failed = CollectiveHandle({(0, 0): ray.put([invalid])}, (1, 1), source_actors={(0, 0): producers[0, 0]})
        with pytest.raises(ray.exceptions.RayTaskError, match="no token length"):
            grid.plan_token_batches("policy", failed, 1, 32, dispatch_profile="grpo_token_packing")
        failed.release()
    finally:
        kill_ray_resources(leader, producers)

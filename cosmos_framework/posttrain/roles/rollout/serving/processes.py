# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Fixed-weight serving processes started by ``AgentRolloutRole`` replicas."""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import math
import os
import random
import resource
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import httpx

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.config.speculative import carries_draft_weights, uses_block_verification
from cosmos_framework.posttrain.roles.rollout.serving import suffix_first
from cosmos_framework.posttrain.roles.rollout.serving.config import (
    PROXY_PORTS,
    RuntimeConfig,
    ServiceHandle,
    ServiceReadiness,
    ServingConfig,
    draft_installs_rank_exchange,
    single_turn_frontend_sizing,
    speculative_config_argument,
    speculative_method,
)
from cosmos_framework.posttrain.roles.rollout.serving.engine_log import EngineLog, close_engine_logs
from cosmos_framework.posttrain.roles.rollout.serving.families import (
    DEFAULT_FAMILY,
    SingleTurn,
    load_family,
    uses_shared_engine_load,
)
from cosmos_framework.posttrain.roles.rollout.serving.forwarder import Forwarder
from cosmos_framework.posttrain.roles.rollout.serving.sharding import SharedAdmission, SharedEngineLoad
from cosmos_framework.posttrain.roles.rollout.serving.tp_ranks import resolve_rank_exchange
from cosmos_framework.posttrain.utils.ucx_devices import interface_ipv4

# Agent Role actors own process groups that must outlive actor exit long enough to be stopped on stdin
# EOF (``stop_process_group``). Other framework actors keep Ray's default child-process termination.
AGENT_ACTOR_ENV = {"RAY_kill_child_processes_on_worker_exit": "0"}


def _stop_all(processes: list[subprocess.Popen], *, term_grace: float = 30.0) -> None:
    """Terminate all owned child processes concurrently before waiting, then SIGKILL stragglers."""
    live = [process for process in reversed(processes) if process.poll() is None]
    for process in live:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + term_grace
    for process in live:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            pass
    for process in live:
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
    for process in live:
        if process.poll() is None:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass


def serving_node_id(rank: int, node_rank: int | None = None) -> str:
    """Keep the head's existing diagnostics and isolate its headless peers on shared storage."""
    return f"{rank}-node-{node_rank}" if node_rank else str(rank)


def serving_tmpdir(rank: int, node_rank: int | None = None) -> Path:
    """This rank's serving scratch directory under the caller's ``TMPDIR``.

    The run owns ``TMPDIR`` and its cleanup (the Env launcher supplies ``/agent-run/runtime/tmp``).
    An unset or relative value, or one under the shared system ``/tmp`` or ``/dev``, is refused
    rather than replaced, so serving scratch never lands outside the run's cleanup scope.
    """
    value = os.environ.get("TMPDIR", "")
    if not os.path.isabs(value):
        raise ValueError(f"agent serving requires an absolute TMPDIR, got {value!r}")
    root = Path(value).resolve()
    for system in (Path("/tmp").resolve(), Path("/dev").resolve()):
        if root == system or system in root.parents:
            raise ValueError(f"agent serving TMPDIR {value} is under {system}; set it to the run's scratch directory")
    return root / f"serving-{serving_node_id(rank, node_rank)}"


def _secret(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as file:
            file.write(secrets.token_urlsafe(32) + "\n")


def stop_process_group(process: subprocess.Popen, *, eof_grace: float, term_grace: float) -> None:
    """Stop an exclusively owned process group: stdin EOF, then SIGTERM, then SIGKILL.

    The group is killed even after its leader exits, since a retained exception or actor can
    outlive the leader while its children still run.
    """
    if process.stdin is not None and not process.stdin.closed:
        process.stdin.close()
    try:
        process.wait(timeout=eof_grace)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=term_grace)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


_VLLM_ALIASES = {
    "-asc": "--api-server-count",
    "-n": "--nnodes",
    "-r": "--node-rank",
    "-tp": "--tensor-parallel-size",
    "-pp": "--pipeline-parallel-size",
    "-pcp": "--prefill-context-parallel-size",
    "-dcp": "--decode-context-parallel-size",
}


def _flag(argument: str) -> str:
    flag = argument.split("=", 1)[0].replace("_", "-")
    # argparse also accepts attached values for one-letter options, e.g. -n2 and -r0.
    if flag[:2] in {"-n", "-r"} and flag[2:].lstrip("+-").isdigit():
        flag = flag[:2]
    return _VLLM_ALIASES.get(flag, flag)


def replay_engine_arguments(extra: tuple[str, ...], width: int) -> tuple[str, ...]:
    """Reserve K+1 scores for Harbor replay. Keep a larger or unlimited user budget."""
    if not width:
        return extra
    for i, arg in enumerate(extra):
        if _flag(arg) != "--max-logprobs":
            continue
        flag, sep, value = arg.partition("=")
        pos = i if sep else i + 1
        current = int(value if sep else extra[pos])
        if current == -1 or current >= width:
            return extra
        replacement = f"{flag}={width}" if sep else str(width)
        return (*extra[:pos], replacement, *extra[pos + 1 :])
    return (*extra, "--max-logprobs", str(width))


def extend_arguments(command: list[str], extra: tuple[str, ...], field: str) -> list[str]:
    """``command`` followed by ``extra``, which may not set a flag ``command`` sets (``--a=b`` sets ``--a``; vLLM
    reads ``_`` in a flag as ``-``)."""
    own = {_flag(argument) for argument in command if argument.startswith("--")}
    flags = {_flag(argument) for argument in extra if argument.startswith("-")}
    if "--nnodes" in own:
        # vLLM 0.30 accepts abbreviated long options. Reserve the opposite frontend mode too,
        # and forbid a second mesh, device remapping or a config file that could inject either.
        own.update(
            {
                "--headless",
                "--api-server-count",
                "--host",
                "--port",
                "--uds",
                "--config",
                "--device-ids",
                "--pipeline-parallel-size",
                "--prefill-context-parallel-size",
                "--decode-context-parallel-size",
                "--enable-elastic-ep",
            }
        )
        flags = {flag.partition(".")[0] for flag in flags}
        taken = sorted(
            flag
            for flag in flags
            if flag.startswith(("-dp", "--data-parallel-"))
            or (flag.startswith("--") and any(name.startswith(flag) for name in own))
        )
    else:
        taken = sorted(flags & own)
    if taken:
        raise ValueError(f"runtime.{field} sets {taken}, which the service sets itself")
    return [*command, *extra]


def extend_environment(own: dict[str, str], extra: dict[str, str]) -> dict[str, str]:
    """This process's environment with ``extra``, then the service's ``own`` variables, which ``extra`` may not set."""
    taken = sorted(set(extra) & set(own))
    if taken:
        raise ValueError(f"runtime.engine_environment sets {taken}, which the service sets itself")
    return {**os.environ, **extra, **own}


def pin_dspark_model_runner(env: dict[str, str], arguments: tuple[str, ...] | list[str]) -> dict[str, str]:
    """Pin vLLM's V2 model runner in ``env`` for a DSpark engine unless ``env`` already chooses a runner.

    vLLM 0.30.0 implements DSpark only in its V2 model runner, yet picks the V1 runner, which refuses DSpark,
    whenever it detects a feature V2 does not support yet (e.g. an installed logits-processor plugin). An
    inherited or ``runtime.engine_environment`` value still wins.
    """
    if speculative_method(arguments) == "dspark":
        env.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    return env


def set_suffix_first(env: dict[str, str], enabled: bool) -> dict[str, str]:
    """Set or clear ``suffix_first.ENVIRONMENT`` in an engine's ``env``: only the runtime setting enables it."""
    env.pop(suffix_first.ENVIRONMENT, None)
    if enabled:
        env[suffix_first.ENVIRONMENT] = "1"
    return env


def rank_exchange_environment(runtime: RuntimeConfig) -> dict[str, str]:
    """The tensor-parallel rank exchange's mode (``tp_ranks``) for every engine of this service, on every node, as the
    engine variable that sets it.

    Resolved once from the shared ``runtime.engine_environment`` and set explicitly in each engine's environment, never
    inherited from a node's own: the ranks of a replica that spans nodes must run one mode, or a rank outside the
    exchange leaves the others waiting in its broadcasts.
    """
    return resolve_rank_exchange(
        runtime.engine_environment,
        tensor_parallel_size=runtime.tensor_parallel_size,
        weight_updates=runtime.weight_updates,
        draft_installs_exchange=draft_installs_rank_exchange(runtime.engine_arguments),
    )


# Keep the owned servers alive past HTTPX's idle pool lifetime and short inter-step gaps.
_SERVER_KEEPALIVE_SECONDS = 30


# Without an explicit DP mesh vLLM reads these ranks from the environment. Multi-node MP
# already has one complete TP world per replica and allocates a private RPC path at launch.
_MP_UNSET_ENV = ("VLLM_DP_SIZE", "VLLM_DP_RANK", "VLLM_DP_RANK_LOCAL", "VLLM_RPC_BASE_PATH")


def engine_environment(
    own: dict[str, str], extra: dict[str, str], output: Path, replica: int, *, node_rank: int | None = None
) -> dict[str, str]:
    """Keep writable compiler caches private to an engine, separate from installed kernel assets."""
    if "TRITON_CACHE_DIR" in extra:
        raise ValueError("runtime.engine_environment sets TRITON_CACHE_DIR, which disables per-device cache isolation")
    engine = f"engine-{serving_node_id(replica, node_rank)}"
    if node_root := os.environ.get("POSTTRAIN_NODE_CACHE_ROOT"):
        root = Path(tempfile.mkdtemp(prefix=engine + "-", dir=node_root))
    else:
        root = output / "cache" / engine
    directories = {
        "VLLM_CACHE_ROOT": "vllm",
        "TRITON_HOME": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "FLASHINFER_WORKSPACE_BASE": "flashinfer",
        "CUDA_CACHE_PATH": "cuda",
    }
    if node_root:
        # Keep Jiterator and extension writes out of the inherited driver directory.
        for name, leaf in (
            ("PYTORCH_KERNEL_CACHE_PATH", "torch-kernels"),
            ("TORCH_EXTENSIONS_DIR", "extensions"),
            ("NUMBA_CACHE_DIR", "numba"),
        ):
            if name not in extra and name not in own:
                (root / leaf).mkdir(mode=0o700)
                directories[name] = leaf
    # Never seed rank-dependent MoE tuning across launches. Honor explicit site overrides.
    autotune = "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
    if autotune not in extra and autotune not in own:
        directories[autotune] = f"flashinfer-autotune-{secrets.token_hex(8)}"
    if node_rank is not None:
        directories["HF_HOME"] = "huggingface"
        if taken := sorted(set(extra).intersection(_MP_UNSET_ENV)):
            raise ValueError(f"runtime.engine_environment sets {taken}, which conflict with multi-node TP")
    # FLASHINFER_CUBIN_DIR is deliberately not owned: its default selects the image's prebuilt
    # package, and an explicit inherited/passthrough path must not be replaced by an empty run cache.
    env = extend_environment(
        {**own, "XDG_CACHE_HOME": str(root), **{key: str(root / value) for key, value in directories.items()}}, extra
    )
    # An explicit Triton directory makes every TP worker publish/load the same cubin paths.
    # Let Inductor place its cache under TORCHINDUCTOR_CACHE_DIR/triton/<device> instead;
    # TRITON_HOME keeps standalone Triton compilation inside this engine's directory.
    env.pop("TRITON_CACHE_DIR", None)
    if node_rank is not None:
        for key in _MP_UNSET_ENV:
            env.pop(key, None)
    env.setdefault("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", str(_SERVER_KEEPALIVE_SECONDS))
    env.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    return env


def _engine_description(output: Path, host: str, rank: int, replica: int, launch_id: str) -> str:
    try:
        node = json.loads((output / f"node-{rank}.json").read_text())
    except FileNotFoundError:
        node = {}
    workers = node.get("workers", []) if node.get("launch_id") == launch_id else []
    pid = next((worker["pid"] for worker in workers if worker["replica"] == replica), "pending")
    return f"engine replica={replica} host={host} pid={pid} log={output / f'engine-{replica}.log'}"


def _port_accepts_connections(family: socket.AddressFamily, host: str, port: int) -> bool:
    if host in {"", "0.0.0.0", "::"}:
        probe_host = "::1" if family == socket.AF_INET6 else "127.0.0.1"
    else:
        probe_host = host
    probe = socket.socket(family, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.1)
        return probe.connect_ex((probe_host, port)) == 0
    except OSError:
        return False
    finally:
        probe.close()


def proxy_listener(
    host: str,
    port: int | None,
    *,
    reuse_port: bool = False,
    allow_existing: bool = False,
    backlog: int = 8192,
) -> socket.socket:
    """The proxy's listening socket on ``port``, or else on a free port of ``PROXY_PORTS`` tried in random order.

    Binding is the choice, so no other process can take the port between them. A configured port that is in use,
    or any error other than a port in use, fails the launch. When ``reuse_port=True`` and ``allow_existing=False``
    (the supervisor's initial bind), any port already accepting connections is treated as ``EADDRINUSE`` so two
    same-UID services never silently co-bind.
    """
    # As uvicorn binds: IPv6 for a host with a colon, accepting IPv4 too.
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    for candidate in [port] if port is not None else random.sample(PROXY_PORTS, len(PROXY_PORTS)):
        if reuse_port and not allow_existing and _port_accepts_connections(family, host, candidate):
            if port is not None:
                raise OSError(errno.EADDRINUSE, f"proxy port {port} is already in use on {host}")
            continue
        try:
            listener = socket.create_server(
                (host, candidate),
                family=family,
                dualstack_ipv6=family == socket.AF_INET6,
                reuse_port=reuse_port,
                backlog=backlog,
            )
        except OSError as error:
            if port is not None or error.errno != errno.EADDRINUSE:
                raise
            continue
        try:
            # asyncio receives an already-bound socket. Set NODELAY here so accepted connections
            # send the response body immediately after headers on persistent HTTP/1.1 connections.
            listener.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            listener.close()
            raise
        return listener
    raise OSError(errno.EADDRINUSE, f"no free proxy port in {PROXY_PORTS[0]}-{PROXY_PORTS[-1]} on {host}")


async def _wait_http(
    url: str,
    processes: list[subprocess.Popen],
    timeout: float,
    token: str = "",
    *,
    uds: str | None = None,
    describe: Callable[[], str] | None = None,
    process_labels: dict[int, str] | None = None,
) -> None:
    deadline = time.monotonic() + timeout
    next_report = time.monotonic() + 60
    headers = {"Authorization": "Bearer " + token} if token else {}
    transport = httpx.AsyncHTTPTransport(uds=uds) if uds is not None else None
    async with httpx.AsyncClient(timeout=5, headers=headers, transport=transport) as client:
        while time.monotonic() < deadline:
            failed = [
                f"{(process_labels or {}).get(p.pid, f'pid={p.pid}')} returncode={p.returncode}"
                for p in processes
                if p.poll() is not None
            ]
            if failed:
                raise RuntimeError(
                    f"service subprocess exited during startup: {failed}; waiting for {describe() if describe else url}"
                )
            try:
                response = await client.get(url)
                if response.status_code == 200:
                    return
            except (httpx.ConnectError, httpx.TimeoutException):
                pass
            if time.monotonic() >= next_report:
                print(f"Waiting for serving startup: {describe() if describe else url}", flush=True)
                next_report = time.monotonic() + 60
            await asyncio.sleep(1)
    raise TimeoutError(f"service did not become ready: {describe() if describe else url}; url={url}")


async def _start_proxy_workers(
    config: ServingConfig,
    resolved: Path,
    rank: int,
    output: Path,
    processes: list[subprocess.Popen],
    process_labels: dict[int, str],
    logs: list,
    admission_fd: int | None,
    *,
    socket_dir: Path,
    load_fd: int | None = None,
) -> list[str]:
    """Start the service's ``config.processes`` proxy workers (``proxy_worker``) on node-local Unix domain
    sockets under ``socket_dir`` and return their socket paths, in worker order, once each answers ``/health``."""
    ready = [serving_tmpdir(rank) / f"proxy-{k}.json" for k in range(config.processes)]
    sockets = [socket_dir / f"p{k}.sock" for k in range(config.processes)]
    pass_fds = tuple(fd for fd in (admission_fd, load_fd) if fd is not None)
    for k, (path, sock_path) in enumerate(zip(ready, sockets, strict=True)):
        path.unlink(missing_ok=True)
        sock_path.unlink(missing_ok=True)
        log = (output / f"proxy-{k}.log").open("a")
        logs.append(log)
        command = [
            sys.executable,
            "-m",
            "cosmos_framework.posttrain.roles.rollout.serving.proxy_worker",
            "--config",
            str(resolved),
            "--index",
            str(k),
            "--ready",
            str(path),
            "--socket",
            str(sock_path),
        ]
        if admission_fd is not None:
            command.extend(["--admission-fd", str(admission_fd)])
        if load_fd is not None:
            command.extend(["--load-fd", str(load_fd)])
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=pass_fds)
        processes.append(process)
        process_labels[process.pid] = f"proxy worker={k} host={socket.gethostname()} pid={process.pid} log={log.name}"
    deadline = time.monotonic() + 120
    while not all(path.is_file() for path in ready):
        failed = [f"{process_labels[p.pid]} returncode={p.returncode}" for p in processes if p.poll() is not None]
        if failed:
            raise RuntimeError(f"service subprocess exited during startup: {failed}")
        if time.monotonic() > deadline:
            raise TimeoutError("proxy workers did not record their endpoints")
        await asyncio.sleep(0.5)
    endpoints = [json.loads(path.read_text())["socket"] for path in ready]
    await asyncio.gather(
        *(
            _wait_http("http://localhost/health", processes, 120, uds=endpoint, process_labels=process_labels)
            for endpoint in endpoints
        )
    )
    return endpoints


async def _start_forwarders(
    config: ServingConfig,
    port: int,
    worker_targets: list[str],
    socket_dir: Path,
    rank: int,
    output: Path,
    processes: list[subprocess.Popen],
    process_labels: dict[int, str],
    logs: list,
) -> None:
    """Start ``config.forwarder_processes`` ``SO_REUSEPORT`` forwarders sharing ``port``."""
    targets_file = socket_dir / "forwarder-targets.json"
    atomic_write_json(str(targets_file), worker_targets)
    ready = [serving_tmpdir(rank) / f"forwarder-{k}.json" for k in range(config.forwarder_processes)]
    for k, path in enumerate(ready):
        path.unlink(missing_ok=True)
        log = (output / f"forwarder-{k}.log").open("a")
        logs.append(log)
        command = [
            sys.executable,
            "-m",
            "cosmos_framework.posttrain.roles.rollout.serving.forwarder",
            "--host",
            config.host,
            "--port",
            str(port),
            "--targets",
            str(targets_file),
            "--ready",
            str(path),
            "--index",
            str(k),
            "--reuse-port",
        ]
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        processes.append(process)
        process_labels[process.pid] = f"forwarder={k} host={socket.gethostname()} pid={process.pid} log={log.name}"
    deadline = time.monotonic() + 60
    while not all(path.is_file() for path in ready):
        failed = [f"{process_labels[p.pid]} returncode={p.returncode}" for p in processes if p.poll() is not None]
        if failed:
            raise RuntimeError(f"forwarder subprocess exited during startup: {failed}")
        if time.monotonic() > deadline:
            raise TimeoutError("forwarder processes did not become ready")
        await asyncio.sleep(0.2)


async def run_node(
    config_path: str,
    hosts: list[str],
    rank: int,
    launch_id: str,
    *,
    watch_stdin: bool = False,
    engine_seed: int | None = None,
    node_rank: int | None = None,
    master_port: int | None = None,
    node_ip: str | None = None,
) -> None:
    """Supervise this node's vLLM processes until cancellation or child failure.

    For multi-node TP, ``rank`` indexes one replica head in ``hosts`` and ``node_rank`` indexes
    this node inside that replica. Only node zero serves HTTP. Single-node engines retain the
    even split across ``hosts`` (possibly several engines per host).

    The first head serves the proxy as ``serving.processes`` worker processes behind one forwarder on the proxy's
    public port (``proxy_listener``, ``forwarder``, ``proxy_worker``). A single-worker SingleTurn service binds
    that port directly.

    Single-turn recipes give every engine their configured seed. Harbor adds the engine index so
    attempts of one group spread over fresh engines use different random streams.
    """
    import torch

    from cosmos_framework.posttrain.roles.rollout.serving.runtime.patch_vllm import apply_patch

    payload = json.loads(Path(config_path).read_text())
    runtime = RuntimeConfig(**payload["runtime"])
    values = dict(payload["proxy"])
    output = Path(values["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    values.setdefault("admin_token_file", str(output / "private" / "admin.token"))
    backend = Path(values.setdefault("backend_token_file", str(output / "private" / "backend.token")))
    multinode = runtime.nodes_per_replica > 1
    if multinode and (
        not isinstance(hosts, list)
        or len(hosts) != runtime.replicas
        or not all(isinstance(host, str) and host.strip() for host in hosts)
    ):
        raise ValueError("multi-node TP requires --hosts to contain one head address per replica")
    if not hosts or runtime.replicas % len(hosts) or not 0 <= rank < len(hosts):
        raise ValueError("runtime replicas must divide evenly across allocated service nodes")
    mp_args: list[str] = []
    if multinode:
        if type(node_rank) is not int or not 0 <= node_rank < runtime.nodes_per_replica:
            raise ValueError(f"--node-rank must be in [0, {runtime.nodes_per_replica}) for multi-node TP")
        if type(master_port) is not int or not 0 < master_port < 65536:
            raise ValueError("multi-node TP requires a valid --master-port")
        if not isinstance(node_ip, str) or not node_ip.strip():
            raise ValueError("multi-node TP requires the local --node-ip")
        mp_args = [
            "--distributed-executor-backend",
            "mp",
            "--nnodes",
            str(runtime.nodes_per_replica),
            "--node-rank",
            str(node_rank),
            "--master-addr",
            hosts[rank],
            "--master-port",
            str(master_port),
        ]
    elif node_rank is not None or master_port is not None or node_ip is not None:
        raise ValueError("--node-rank, --master-port and --node-ip require multi-node TP")
    headless = bool(node_rank)
    coordinator = rank == 0 and not headless
    node_id = serving_node_id(rank, node_rank)
    networked = multinode or len(hosts) > 1
    local_replicas = runtime.replicas // len(hosts)
    first = rank * local_replicas
    _token = backend.read_text().strip()
    workers = tuple(
        f"http://{hosts[i // local_replicas] if networked else '127.0.0.1'}:{runtime.engine_port + i}"
        for i in range(runtime.replicas)
    )
    current = asyncio.current_task()
    if watch_stdin:

        def parent_closed() -> None:
            if not os.read(sys.stdin.fileno(), 1):
                asyncio.get_running_loop().remove_reader(sys.stdin.fileno())
                current.cancel()

        asyncio.get_running_loop().add_reader(sys.stdin.fileno(), parent_closed)
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, current.cancel)
    speculative = speculative_config_argument(runtime.engine_arguments) or {}
    values.update(
        router_url=f"http://127.0.0.1:{runtime.router_port}",
        worker_urls=workers,
        tensor_parallel_size=runtime.tensor_parallel_size,
        tokenizer_path=runtime.model_path,
        weight_updates=runtime.weight_updates,
        routed_experts=runtime.return_routed_experts,
        speculative_draft=carries_draft_weights(speculative),
    )
    values["speculative_draft_unloaded"] = values["speculative_draft"] and runtime.load_format == "dummy"
    if values.get("weight_update_mode") == "retract" and runtime.sleep_level is not None:
        # A sleeping engine frees its KV cache for the trainer: a retract pause would span the whole step.
        raise ValueError("serving.weight_update_mode=retract needs engines that never sleep (runtime.sleep_level)")
    family = load_family(values.get("model_family", DEFAULT_FAMILY))
    if family is SingleTurn:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.usage.usage_lib import UsageContext

        # vLLM uses different scheduler defaults for its CLI and Python LLM on some GPUs.
        # Resolve them here, on this rollout node, just as the in-process recipe does.
        tokens, sequences = EngineArgs.get_batch_defaults(runtime.tensor_parallel_size)
        max_num_seqs = runtime.max_num_seqs or sequences[UsageContext.LLM_CLASS]
        engine_capacity = runtime.replicas * max_num_seqs
        values.setdefault("router_max_connections", engine_capacity)
        values.setdefault("engine_max_num_seqs", max_num_seqs)
        if coordinator:
            cores = len(os.sched_getaffinity(0))
            auto_workers, auto_forwarders = single_turn_frontend_sizing(
                values, replicas=runtime.replicas, total_concurrent=engine_capacity, cores=cores
            )
            values["processes"] = auto_workers
            values["forwarder_processes"] = auto_forwarders
            print(
                f"Single-turn serving frontend sizing: replicas={runtime.replicas} concurrent={engine_capacity} "
                f"cpu_affinity={cores} processes={values['processes']} "
                f"forwarder_processes={values['forwarder_processes']}",
                flush=True,
            )
        # vLLM takes max(request interval, engine interval). Honor an explicit worker interval, including 1.
        if any(_flag(arg) == "--stream-interval" for arg in runtime.engine_arguments):
            values["single_turn_stream_interval"] = 1
        # Each replica has its own URL. Its API process owns the prepared tensors used by its siblings.
        scheduler_args = ["--max-num-batched-tokens", str(tokens[UsageContext.LLM_CLASS])]
        if not headless:
            scheduler_args += ["--api-server-count", "1"]
        media_limits: list[str] = []
    else:
        max_num_seqs = runtime.max_num_seqs
        policies = (values.get("multi_turn_session_routing"), values.get("multi_turn_eval_session_routing"))
        if "least_load" in policies and runtime.replicas > 1 and max_num_seqs is not None:
            # When vLLM sizes the scheduler itself, read the live limit at qualification.
            values["engine_max_num_seqs"] = max_num_seqs
        scheduler_args = []
        media_limits = ["--limit-mm-per-prompt", json.dumps({"image": runtime.max_images_per_prompt, "video": 2})]
    config = ServingConfig(**values)
    engine_arguments = replay_engine_arguments(
        runtime.engine_arguments, config.sampler_top_k if config.sampling_support_replay else 0
    )
    # Uvicorn controls HTTP access logs independently of the vLLM logger.
    if not headless and not any(_flag(arg) == "--uvicorn-log-level" for arg in engine_arguments):
        engine_arguments = ("--uvicorn-log-level", "warning", *engine_arguments)
    if coordinator:
        # Only the proxy's node reads the interface, once per launch and before any engine starts; an ingress
        # origin (``advertise_url``) replaces it for sandboxes only.
        try:
            advertised = interface_ipv4(config.advertise_interface)
        except OSError as error:
            raise ValueError(
                f"serving.advertise_interface {config.advertise_interface!r} has no IPv4 address on "
                f"{socket.gethostname()}: {error}"
            ) from error
        # Every proxy worker and the forwarder keep a core busy under load: a proxy that would share cores among
        # them refuses to start instead of serving its sessions short.
        cores = len(os.sched_getaffinity(0))
        direct = family is SingleTurn and config.processes == 1 and config.forwarder_processes == 1
        required_cores = config.processes + (0 if direct else config.forwarder_processes)
        if required_cores > cores:
            raise ValueError(
                f"serving.processes={config.processes} and the forwarder need {required_cores} cores; this "
                f"node allows {cores} (raise serving.sessions_per_process)"
            )
        soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        per_front = -(-config.router_max_connections // max(1, config.forwarder_processes)) * 2 + 1024
        if soft_nofile != resource.RLIM_INFINITY and soft_nofile < per_front:
            target_nofile = (
                per_front if hard_nofile == resource.RLIM_INFINITY else min(hard_nofile, max(per_front, soft_nofile))
            )
            if target_nofile > soft_nofile:
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (target_nofile, hard_nofile))
                    soft_nofile = target_nofile
                except (OSError, ValueError):
                    pass
        if soft_nofile != resource.RLIM_INFINITY and soft_nofile < per_front:
            print(
                f"WARNING: RLIMIT_NOFILE={soft_nofile} may be too low for expected per-forwarder FDs (~{per_front})",
                flush=True,
            )
        atomic_write_json(str(output / "resolved-serving.json"), asdict(config))
        print(
            "Serving model sources: "
            + json.dumps(
                {
                    "model_path": runtime.model_path,
                    "tokenizer_path": runtime.model_path,
                    "served_model_name": config.model,
                    "model_family": config.model_family,
                    "chat_template": family.chat_template or "model tokenizer template",
                    "chat_template_file_sha256": family.file_digests()[family.chat_template]
                    if family.chat_template
                    else None,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    family.validate_artifact(runtime.model_path)
    # A service can receive sampled requests even if its initial probe is greedy.
    snapshot_supported = apply_patch(
        check=True,
        require_r3_snapshot=runtime.requires_r3_patch,
        require_block_verification=uses_block_verification(speculative),
    )
    r3_env = runtime.r3_environment(snapshot_supported=snapshot_supported)
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if gpu_ids == [""]:
        gpu_ids = [str(i) for i in range(torch.cuda.device_count())]
    local_tp = runtime.tensor_parallel_size // runtime.nodes_per_replica
    required = local_replicas * local_tp
    if len(gpu_ids) < required:
        raise ValueError(f"runtime requires {required} allocated GPUs, observed {len(gpu_ids)}")
    engine_gpus = [gpu_ids[i * local_tp : (i + 1) * local_tp] for i in range(local_replicas)]
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(output / "cache")))
    own = dict(
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        AGENT_MEDIA_ROOT=str(output / "media"),
        AGENT_MEDIA_CACHE_BYTES=str(runtime.processed_media_cache_bytes),
        POSTTRAIN_SINGLE_TURN_PROMPTS="1" if family is SingleTurn else "0",
        POSTTRAIN_ENGINE_METRICS="1" if runtime.engine_metrics else "0",
        POSTTRAIN_SAMPLER_TOP_K=str(config.sampler_top_k),
        VLLM_API_KEY=_token,
        TMPDIR=str(serving_tmpdir(rank, node_rank)),
        HF_HOME=str(cache / "huggingface"),
        XDG_CACHE_HOME=str(cache),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if node_ip is not None:
        own["VLLM_HOST_IP"] = node_ip
    if runtime.weight_updates:
        # vLLM registers the weight/pause/sleep/collective-RPC routes only in dev mode, and IPC handles
        # cross HTTP pickled; both are enabled only for an engine that receives training weights.
        own.update(VLLM_SERVER_DEV_MODE="1", VLLM_ALLOW_INSECURE_SERIALIZATION="1")
    env = {**os.environ, **own}
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    tp_rank_exchange = rank_exchange_environment(runtime)
    # Every command and environment is built, its passthrough checked, before any process starts.
    engines = []
    for local_index in range(local_replicas):
        i = first + local_index
        worker_env = engine_environment(
            {
                **own,
                **r3_env,
                "CUDA_VISIBLE_DEVICES": ",".join(engine_gpus[local_index]),
                "AGENT_WORKER_ID": f"{socket.gethostname()}:{runtime.engine_port + i}",
            },
            runtime.engine_environment,
            output,
            i,
            node_rank=node_rank,
        )
        pin_dspark_model_runner(worker_env, runtime.engine_arguments)
        set_suffix_first(worker_env, runtime.suffix_first_speculation)
        worker_env.update(tp_rank_exchange)
        frontend = (
            ["--headless"]
            if headless
            else ["--host", "0.0.0.0" if networked else "127.0.0.1", "--port", str(runtime.engine_port + i)]
        )
        command = [
            sys.executable,
            "-m",
            "cosmos_framework.posttrain.roles.rollout.serving.server",
            runtime.model_path,
            "--served-model-name",
            config.model,
            "--revision",
            config.revision,
            "--tokenizer-revision",
            config.revision,
            *frontend,
            *mp_args,
            "--tensor-parallel-size",
            str(runtime.tensor_parallel_size),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(config.max_model_len),
            "--gpu-memory-utilization",
            str(runtime.gpu_memory_utilization),
            *(["--max-num-seqs", str(max_num_seqs)] if max_num_seqs is not None else []),
            *scheduler_args,
            *family.engine_arguments(),
            "--mm-processor-cache-gb",
            format(runtime.mm_processor_cache_gb, "g"),
            *media_limits,
        ]
        if runtime.weight_updates:
            # Multi-turn training records behavior logprobs; single-turn GRPO retains the recipe's raw scores.
            command += [
                "--weight-transfer-config",
                json.dumps({"backend": "ipc"}),
                "--worker-extension-cls",
                "cosmos_framework.posttrain.roles.rollout.serving.weight_extension.PosttrainWeightExtension",
                "--logprobs-mode",
                SingleTurn.logprobs_mode(config.sampler_top_k)
                if family is SingleTurn
                else family.training_logprobs_mode,
            ]
        if runtime.load_format != "auto":
            command += ["--load-format", runtime.load_format]
        if runtime.sleep_level is not None:
            command.append("--enable-sleep-mode")
        if runtime.return_routed_experts:
            command.append("--enable-return-routed-experts")
        if engine_seed is not None:
            # The single-turn recipe gives every native LLM the configured seed. Explicitly
            # spread sibling ranges already carry their own stable per-draw seeds.
            seed = engine_seed if family is SingleTurn else engine_seed + i
            command += ["--seed", str(seed)]
        engines.append((i, extend_arguments(command, engine_arguments, "engine_arguments"), worker_env))
    router = extend_arguments(
        [
            "vllm-router",
            "--host",
            "127.0.0.1",
            "--port",
            str(runtime.router_port),
            "--worker-urls",
            *workers,
            "--policy",
            "consistent_hash",
            "--disable-retries",
            "--request-timeout-secs",
            str(math.ceil(config.request_timeout)),
        ],
        runtime.router_arguments,
        "router_arguments",
    )
    processes: list[subprocess.Popen] = []
    process_labels: dict[int, str] = {}
    engine_logs: list[EngineLog] = []
    logs = []
    tasks = []
    listener: socket.socket | None = None

    async def watch_processes() -> None:
        while True:
            for process in processes:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"service subprocess exited: {process_labels[process.pid]} returncode={process.returncode}"
                    )
            await asyncio.sleep(1)

    # Unix IPC endpoints must fit in sockaddr_un even when the shared run path is long.
    # vLLM gives every endpoint a UUID; only those local sockets live here.
    # Multi-node launches mount the run scratch under a short path on every node.
    rpc_directory = tempfile.TemporaryDirectory(prefix="pt-rpc-", dir=env["TMPDIR"] if multinode else "/tmp")
    try:
        for i, command, worker_env in engines:
            worker_env.setdefault("VLLM_RPC_BASE_PATH", rpc_directory.name)
            engine_log = EngineLog(output / f"engine-{serving_node_id(i, node_rank)}.log")
            engine_logs.append(engine_log)
            process = engine_log.spawn(command, worker_env)
            processes.append(process)
            engine_log.start_copy()
            process_labels[process.pid] = (
                f"engine replica={i} host={socket.gethostname()} pid={process.pid} "
                f"log={engine_log.remote} local={engine_log.local}"
            )
        atomic_write_json(
            str(output / f"node-{node_id}.json"),
            {
                "rank": rank,
                **({"node_rank": node_rank} if multinode else {}),
                "launch_id": launch_id,
                "hostname": socket.gethostname(),
                "source": str(Path(__file__).resolve()),
                "r3_optimizations": r3_env,
                "multi_turn_session_routing": config.multi_turn_session_routing,
                "multi_turn_eval_session_routing": config.multi_turn_eval_session_routing,
                "workers": [
                    {
                        "replica": first + i,
                        **({} if headless else {"url": workers[first + i]}),
                        "pid": process.pid,
                        "engine_log": engine_logs[i].metadata,
                        "gpu_ids": engine_gpus[i],
                        "max_num_seqs": max_num_seqs,
                    }
                    for i, process in enumerate(processes)
                ],
            },
        )
        if headless:
            # The head's HTTP readiness covers the entire TP world; followers only own their local process.
            await watch_processes()
            return
        await asyncio.gather(
            *(
                _wait_http(
                    workers[i] + "/health",
                    processes,
                    runtime.startup_timeout,
                    _token,
                    describe=lambda i=i: _engine_description(output, hosts[rank], rank, i, launch_id),
                    process_labels=process_labels,
                )
                for i in range(first, first + local_replicas)
            )
        )
        if not coordinator:
            await watch_processes()
            return
        await asyncio.gather(
            *(
                _wait_http(
                    workers[i] + "/health",
                    processes,
                    runtime.startup_timeout,
                    _token,
                    describe=lambda i=i: _engine_description(
                        output, hosts[i // local_replicas], i // local_replicas, i, launch_id
                    ),
                    process_labels=process_labels,
                )
                for i in range(len(workers))
            )
        )
        log = (output / "router.log").open("a")
        logs.append(log)
        process = subprocess.Popen(router, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append(process)
        process_labels[process.pid] = f"router host={socket.gethostname()} pid={process.pid} log={log.name}"
        await _wait_http(
            config.router_url + "/health",
            processes,
            120,
            describe=lambda: process_labels[process.pid],
            process_labels=process_labels,
        )
        # The service's one public port is bound first; the workers then bind node-local UDS sockets.
        use_multi_forwarder = not direct and config.forwarder_processes > 1
        listener = proxy_listener(config.host, config.port, reuse_port=use_multi_forwarder)
        port = listener.getsockname()[1]
        if direct:
            # Sibling draws can number in the thousands. A single worker has no sessions to shard.
            import uvicorn

            from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app

            server = uvicorn.Server(
                uvicorn.Config(
                    create_app(config),
                    log_level="warning",
                    access_log=False,
                    timeout_keep_alive=_SERVER_KEEPALIVE_SECONDS,
                )
            )
            serving = asyncio.create_task(server.serve(sockets=[listener]))
            tasks.append(serving)
        else:
            # Anonymous, node-local tmpfs storage belongs only to this launch. The last worker
            # closes the inherited descriptors on exit, including when the supervisor fails.
            with (
                (
                    tempfile.TemporaryFile(dir="/dev/shm")
                    if config.weight_updates and config.processes > 1
                    else nullcontext()
                ) as gate_file,
                (
                    tempfile.TemporaryFile(dir="/dev/shm")
                    if config.processes > 1
                    and uses_shared_engine_load(
                        family,
                        direct_group_affinity=config.direct_group_affinity,
                        multi_turn_session_routing=config.multi_turn_session_routing,
                        multi_turn_eval_session_routing=config.multi_turn_eval_session_routing,
                        replicas=runtime.replicas,
                    )
                    else nullcontext()
                ) as load_file,
            ):
                gate = SharedAdmission(gate_file.fileno()) if gate_file is not None else None
                if gate is not None:
                    gate.write(False, None)
                if load_file is not None:
                    SharedEngineLoad.initialize(load_file.fileno(), len(config.worker_urls), max_num_seqs or 128)
                worker_sockets = await _start_proxy_workers(
                    config,
                    output / "resolved-serving.json",
                    rank,
                    output,
                    processes,
                    process_labels,
                    logs,
                    gate.fd if gate is not None else None,
                    socket_dir=Path(rpc_directory.name),
                    load_fd=load_file.fileno() if load_file is not None else None,
                )
                if gate is not None:
                    gate.set_sockets(worker_sockets)
            if use_multi_forwarder:
                await _start_forwarders(
                    config,
                    port,
                    worker_sockets,
                    Path(rpc_directory.name),
                    rank,
                    output,
                    processes,
                    process_labels,
                    logs,
                )
                # All SO_REUSEPORT child forwarders are bound; close supervisor's probe listener so
                # only dedicated forwarder processes accept client traffic.
                listener.close()
                listener = None
            else:
                serving = asyncio.create_task(Forwarder(worker_sockets).serve(listener))
                tasks.append(serving)
        watching = asyncio.create_task(watch_processes())
        tasks.append(watching)
        await _wait_http(
            f"http://127.0.0.1:{port}/health",
            processes,
            120,
            describe=lambda: f"proxy host={socket.gethostname()} pid={os.getpid()} log={output / f'role-{rank}.log'}",
            process_labels=process_labels,
        )
        if config.advertise_url is not None:
            # The ingress forwards to this listener only once both answer.
            await _wait_http(
                config.advertise_url + "/health",
                processes,
                runtime.startup_timeout,
                describe=lambda: f"proxy ingress {config.advertise_url}",
                process_labels=process_labels,
            )
        internal = f"http://{advertised}:{port}"
        handle = ServiceHandle(
            config.advertise_url or internal,
            config.admin_token_file,
            config.model,
            str(output / "service-ready.json"),
            internal_url=internal,
            max_num_seqs=max_num_seqs,
            request_timeout=config.request_timeout,
        )
        atomic_write_json(handle.ready_file, asdict(ServiceReadiness(launch_id, handle)))
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        if watch_stdin:
            asyncio.get_running_loop().remove_reader(sys.stdin.fileno())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if listener is not None:
            listener.close()
        _stop_all(processes)
        close_engine_logs(engine_logs)
        for log in logs:
            log.close()
        rpc_directory.cleanup()
        atomic_write_json(
            str(output / f"node-{node_id}-exit.json"),
            {"time": time.time(), "returncodes": [p.poll() for p in processes]},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--hosts", required=True, help="Ordered service hosts; one head per replica for multi-node TP")
    parser.add_argument("--rank", required=True, type=int)
    parser.add_argument("--node-rank", type=int, help="Zero-based node index within a multi-node TP replica")
    parser.add_argument("--master-port", type=int, help="Rendezvous port on this replica's head")
    parser.add_argument("--node-ip", help="Local bound IP for vLLM multi-node TP")
    parser.add_argument("--launch-id", required=True)
    parser.add_argument("--engine-seed", type=int, default=None, help="Engine i of the service samples with seed + i")
    parser.add_argument("--policy-directory", help="Run-owned policy proxy output directory")
    args = parser.parse_args()
    try:
        if args.policy_directory:
            from cosmos_framework.posttrain.roles.rollout.serving.policy_process import run_policy

            if args.rank != 0:
                raise ValueError("Policy proxy currently requires one node-local replica")
            asyncio.run(run_policy(args.config, args.policy_directory, json.loads(args.hosts)[0]))
        else:
            asyncio.run(
                run_node(
                    args.config,
                    json.loads(args.hosts),
                    args.rank,
                    args.launch_id,
                    watch_stdin=True,
                    engine_seed=args.engine_seed,
                    node_rank=args.node_rank,
                    master_port=args.master_port,
                    node_ip=args.node_ip,
                )
            )
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    main()

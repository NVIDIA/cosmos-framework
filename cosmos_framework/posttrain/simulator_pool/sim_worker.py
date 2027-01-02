# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Outbound reverse-poll GPU worker serving isolated, protocol-agnostic EAI 3.0 HTTP simulator slots.

Runs inside any official robotics simulator container (``efe-robolab``, ``efe-libero-classic``, ``efe-libero-pro2``,
``efe-robouniverse``, ``efe-robodojo``, ``efe-aa-robotics``, etc.) with NO public ingress:
- Connects outbound to ``SIM_BROKER_URL`` via ``/worker/register``, ``/worker/poll``, and raw binary ``SPW1``
  ``/worker/reply`` (retrying up to ``MAX_MOVE_TIMEOUT_S = 900 s`` until the broker accepts or closes the call).
- Hosts ``SIM_SLOTS`` isolated concurrent slots (``127.0.0.1:{8100+slot}`` with a per-episode random
  ``RCB_SIM_TOKEN`` that never leaves the worker).
- Proxies pure EAI 3.0 HTTP + ``rcb1`` binary calls (``op="http"``) under ``_slot_lock(slot)`` with zero MCP or
  dialect coupling; all dialects (``eai_mcp_server.py``, raw ``rcb_client.py``, ``dsh_solve``, ``ora``) run inside
  the CPU agent sandbox.
- Delegates release grading directly to the official Harbor ``grade.py`` (+ ``receipt.py``) or task ``test.sh``,
  and tears down the simulator's entire process group cleanly.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import copy
import hashlib
import io
import itertools
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cosmos_framework.posttrain.simulator_pool.sim_broker_client import MAX_MOVE_TIMEOUT_S
from cosmos_framework.posttrain.simulator_pool.wire import (
    ACTION_SEQ_HEADER,
    IMAGE_ENCODING_HEADER,
    encode_worker_reply,
    inspect_rcb1_meta,
    invalid_native_reason,
    is_safe_http_subpath,
    parse_image_encoding_header,
    tcp_keepalive_options,
    transcode_rcb1_bytes_to_jpeg,
)

try:
    from cosmos_framework.posttrain.simulator_pool.worker import (
        _group_runs,
        cpu_memory_limit_mib,
        cpu_memory_used_mib,
        exit_code,
        gpu_readings,
        gpu_total_mib,
        local_gpus,
    )
    from cosmos_framework.posttrain.simulator_pool.worker import (
        stop as stop_process,
    )
except ImportError:  # pragma: no cover - allows running standalone outside the internal repository checkout

    def local_gpus() -> list[int]:
        return [0]

    def gpu_total_mib() -> dict[int, int]:
        return {}

    def gpu_readings(gpus: list[int]) -> dict[int, dict[str, int]]:
        return {}

    def cpu_memory_limit_mib() -> int | None:
        return None

    def cpu_memory_used_mib() -> int | None:
        return None

    def _group_runs(group: int) -> bool:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return False
        return True

    def exit_code(process: subprocess.Popen[Any]) -> int | None:
        if process.returncode is None and process.poll() is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return process.returncode

    def stop_process(process: subprocess.Popen[Any], grace: float = 10.0) -> None:
        if exit_code(process) is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=grace)
                if not _group_runs(process.pid):
                    return
            except subprocess.TimeoutExpired:
                continue


USER_AGENT = "simpool-worker/1.0"
# Keep trying to deliver a finished command's answer for as long as a broker can wait (tracked change).
REPLY_RETRY_S = MAX_MOVE_TIMEOUT_S

_FORWARDED_REQ_HEADERS = frozenset(
    {
        "content-type",
        "accept",
        "user-agent",
        IMAGE_ENCODING_HEADER.lower(),
        ACTION_SEQ_HEADER.lower(),
    }
)
_FORWARDED_RESP_HEADERS = frozenset({"content-type", "cache-control", "allow", "x-rcb-completed"})


def _log(msg: str) -> None:
    print(f"sim-worker: {msg}", file=sys.stderr, flush=True)


# The trial settings a simulator may take from its request, as ``harbor/robotics/pool``'s TRIAL_CONTROLS (this worker
# runs standalone in simulator images, so it keeps its own copy); anything else in a request is refused.
TRIAL_CONTROLS = (
    "RCB_ENABLE_DEPTH",
    "RCB_DISABLE_DEPTH",
    "RCB_ENABLE_POINT_HELPER",
    "RCB_STOP_ON_SUCCESS",
    "RCB_ROBOLAB_DEVICE",
    "RCB_ROBOLAB_DISABLE_SLEEP",
    "RCB_ROBOLAB_SETTLE_STEPS",
    "RCB_ROBOLAB_CAMERAS",
    "RCB_WAYPOINT_SETTLE_S",
    "RCB_WAYPOINT_TOL_M",
    "ROBOLAB_SDG_SEED",
    "RCB_KIT_ARGS",
    # Never set by the worker itself: each suite enforces its own official step budget unless a request names one.
    "RCB_STEP_LIMIT",
)


def _trial_controls(payload: dict[str, Any]) -> dict[str, str]:
    raw = payload.get("trial_controls")
    if raw is None:
        return {}
    if not isinstance(raw, dict) or any(
        name not in TRIAL_CONTROLS or not isinstance(v, str) for name, v in raw.items()
    ):
        raise ValueError(f"trial_controls may set only {list(TRIAL_CONTROLS)} to strings; got {raw!r}")
    return dict(raw)


def _simulator_sha256(task_dir: Path) -> str:
    """The digest of a task's simulator/ folder exactly as ``harbor/robotics/pool.simulator_sha256`` computes it."""
    digest = hashlib.sha256()
    for path in sorted((task_dir / "simulator").rglob("*")):
        if path.is_file():
            name = path.relative_to(task_dir).as_posix()
            digest.update(f"{name}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return f"sha256:{digest.hexdigest()}"


def _invalid_release(payload: dict[str, Any], reason: str, *, rc: int = 1) -> dict[str, Any]:
    """A ``finalize-sim`` payload that must not be graded: no verdict archive (``collect_from_pool`` then leaves the
    sandbox's data dir empty and ``grade.py`` reports an infrastructure error), with ``infra_error = 1`` and the reason.
    """
    return {
        **payload,
        "finalize_rc": rc or 1,
        "has_final": False,
        "infra_error": 1,
        "artifacts_tar_xz_b64": "",
        "error": reason,
    }


# Suites whose official verifier requires a ``receipt.py`` beside ``grade.py``.
_RECEIPT_SUITES = frozenset({"robodojo"})

# Worker environment variables that task-supplied code (finalize-sim, grade.py, receipt.py, test.sh) never receives.
_SECRET_ENV = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|ACCESS_KEY|PRIVATE_KEY", re.IGNORECASE)


def _task_environ() -> dict[str, str]:
    """The worker's environment without its secrets (e.g. ``SIM_BROKER_TOKEN``), for task-supplied scripts."""
    return {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}


def _harbor_verifier(result: dict[str, Any]) -> dict[str, Any]:
    """Keep ``reward.json`` finite numeric (Harbor refuses non-numeric/non-finite values); move the rest to ``pool_meta.json``."""
    verifier = result.get("verifier")
    reward = verifier.get("reward.json") if isinstance(verifier, dict) else None
    if not isinstance(reward, dict):
        return result
    numeric = {
        k: float(v) if isinstance(v, bool) else v
        for k, v in reward.items()
        if isinstance(v, (int, float)) and (isinstance(v, bool) or math.isfinite(v))
    }
    if bool(numeric.get("infra_error")):
        # Prevent an infra/grading failure from reporting a winning reward, success, or score.
        numeric["infra_error"] = 1
        numeric["reward"] = 0.0
        if "success" in numeric:
            numeric["success"] = 0.0
        if "score" in numeric:
            numeric["score"] = 0.0
    elif "reward" not in numeric:
        if "success" in numeric:
            numeric["reward"] = float(numeric["success"])
        elif "score" in numeric:
            numeric["reward"] = float(numeric["score"])
        else:
            numeric["reward"] = 0.0
    meta = {k: v for k, v in reward.items() if k not in numeric}
    verifier = {**verifier, "reward.json": numeric}
    if meta:
        verifier["pool_meta.json"] = meta
    return {**result, "verifier": verifier}


def _make_keepalive_requests_session(*, pool_connections: int, pool_maxsize: int) -> Any:
    """Build a ``requests.Session`` with TCP keepalive socket options, or ``None`` if ``requests`` is absent."""
    try:
        import requests
        from requests.adapters import HTTPAdapter
    except ImportError:
        return None

    ka_opts = tcp_keepalive_options()

    class _KeepAliveAdapter(HTTPAdapter):
        def init_poolmanager(self, connections: int, maxsize: int, block: bool = False, **pool_kwargs: Any) -> Any:
            pool_kwargs.setdefault("socket_options", ka_opts)
            return super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)

    sess = requests.Session()
    sess.trust_env = False
    adapter = _KeepAliveAdapter(pool_connections=pool_connections, pool_maxsize=pool_maxsize)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    return sess


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> Any:
        return None


@dataclass
class _SlotState:
    slot: int
    sim_id: str
    port: int
    sim_token: str
    work_dir: Path
    task_dir: Path
    data_dir: Path
    verifier_dir: Path
    process: subprocess.Popen[Any] | None = None
    suite_runtime_path: Path | None = None
    is_v2a: bool = False
    graded_in_sandbox: bool = False  # the release returns the native finalize-sim payload, ungraded
    trial_controls: dict[str, str] = field(default_factory=dict)
    primary_reward: str | None = None  # the run's reward.json key that scores the trial, when not reward/success/score
    teardown_pending: bool = False  # Only a matching close may retry a failed teardown.
    terminal_http_error: dict[str, Any] | None = None  # Reject moves already queued behind an invalid response.


def _primary_reward(payload: dict[str, Any]) -> str | None:
    """The open request's optional run-level ``primary_reward``: ``None`` or a non-empty metric name."""
    raw = payload.get("primary_reward")
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip() or raw.strip() == "infra_error":
        raise ValueError(f"primary_reward must be a metric name other than infra_error, or null; got {raw!r}")
    return raw.strip()


def _gpu_uuids() -> dict[int, str]:
    """Return ``{gpu_index: gpu_uuid}`` from ``nvidia-smi``, or ``{}`` when unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        )
    except Exception:  # noqa: BLE001
        return {}
    uuids: dict[int, str] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1]:
            uuids[int(parts[0])] = parts[1]
    return uuids


class SimWorker:
    """Reverse-poll multi-slot GPU worker hosting protocol-agnostic EAI 3.0 HTTP simulators."""

    def __init__(
        self,
        *,
        broker_url: str,
        token: str | None = None,
        worker_id: str | None = None,
        worker_group: str = "",
        slot_capacity: int = 1,
        sim_base_port: int = 8100,
        work_root: Path | str = "/tmp/simpool_slots",
        dataset_dir: Path | str = "/work/dataset",
        poll_wait_s: float = 20.0,
        start_timeout_s: float = 600.0,
        max_concurrent_starts: int = 0,
        enable_mps: bool = True,
        gpus: dict[int, int | None] | None = None,
        cpu_memory_mib: int | None = None,
        open_hook: Callable[[int, dict[str, Any]], _SlotState] | None = None,
        release_hook: Callable[[_SlotState, float], dict[str, Any]] | None = None,
    ) -> None:
        self.broker_url = broker_url.rstrip("/")
        self.token = token or None
        self.worker_id = worker_id or f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
        self.worker_group = worker_group
        self.slot_capacity = max(1, int(slot_capacity))
        self.sim_base_port = int(sim_base_port)
        self.work_root = Path(work_root)
        self.dataset_dir = Path(dataset_dir)
        self.poll_wait_s = float(poll_wait_s)
        self.start_timeout_s = float(start_timeout_s)
        self.max_concurrent_starts = max(0, int(max_concurrent_starts))
        self.enable_mps = bool(enable_mps)
        self._start_sem: threading.Semaphore | None = (
            threading.Semaphore(self.max_concurrent_starts) if self.max_concurrent_starts > 0 else None
        )
        self._gpu_uuids: dict[int, str] = {}
        self._mps_pipes: dict[int, Path] = {}
        self._mps_procs: list[subprocess.Popen[Any]] = []
        warm_env = os.environ.get("SIM_WARM_CACHE_DIR", "").strip()
        if warm_env.lower() in ("0", "false", "no", "off", "none"):
            self.warm_cache_dir: Path | None = None
        elif warm_env:
            self.warm_cache_dir = Path(warm_env)
        else:
            self.warm_cache_dir = self.work_root / "_warm_cache"
        self._warm_seed_lock = threading.Lock()
        self._warm_cache_not_applicable = False
        self._warm_cache_flushed = False
        self._active_warm_cache: Path | None = (
            self.warm_cache_dir
            if (self.warm_cache_dir is not None and (self.warm_cache_dir / ".warm_ready").is_file())
            else None
        )
        if gpus is None:
            detected = local_gpus()
            totals = gpu_total_mib()
            self.gpus: dict[int, int | None] = {g: totals.get(g) for g in detected}
        else:
            self.gpus = dict(gpus)
        # The RAM its simulators share (container limit capped by MemTotal, as the official pool worker reads it):
        # the broker admits a slot only where its declared cpu_memory_mib still fits (tracked change).
        self.cpu_memory_mib = cpu_memory_limit_mib() if cpu_memory_mib is None else cpu_memory_mib
        self._open_hook = open_hook
        self._release_hook = release_hook

        self._lock = threading.Lock()
        self._slots: dict[int, _SlotState] = {}
        # One lock per slot: an open, http, release, or close of a slot never runs beside another of the same slot.
        self._slot_locks: dict[int, threading.Lock] = {}
        # Queued and running non-probe command IDs, so the broker can confirm whether a timed-out call finished.
        self._inflight_cmds: set[str] = set()
        self._stop = threading.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=max(4, self.slot_capacity * 2),
            thread_name_prefix=f"worker-{self.worker_id}",
        )
        self._session: Any = _make_keepalive_requests_session(
            pool_connections=64, pool_maxsize=max(64, self.slot_capacity * 2)
        )
        self._local_session: Any = _make_keepalive_requests_session(
            pool_connections=max(8, self.slot_capacity), pool_maxsize=max(16, self.slot_capacity * 2)
        )
        self._urllib_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _http(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | bytes | None = None,
        *,
        content_type: str = "application/json",
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        url = self.broker_url + path
        headers = {"User-Agent": USER_AGENT, "Content-Type": content_type}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if isinstance(body, (bytes, bytearray, memoryview)):
            data: bytes | None = bytes(body)
        elif body is not None:
            data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        else:
            data = None
        if self._session is not None:
            resp = self._session.request(
                method, url, data=data, headers=headers, timeout=timeout, allow_redirects=False
            )
            if resp.status_code >= 400:
                raise urllib.error.HTTPError(url, resp.status_code, resp.reason, resp.headers, None)
            return resp.json()
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        with self._urllib_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def register(self) -> dict[str, Any]:
        payload = {
            "worker_id": self.worker_id,
            "worker_group": self.worker_group,
            "slot_capacity": self.slot_capacity,
            "gpus": {str(k): v for k, v in self.gpus.items()},
            "cpu_memory_mib": self.cpu_memory_mib,
            "readings": {"gpus": gpu_readings(list(self.gpus)), "cpu_memory_used_mib": cpu_memory_used_mib()},
        }
        return self._http("POST", "/worker/register", payload, timeout=30.0)

    def poll_once(self, wait_s: float | None = None) -> dict[str, Any] | None:
        cmds = self.poll_batch(wait_s=wait_s, max_batch=1)
        return cmds[0] if cmds else None

    def poll_batch(self, wait_s: float | None = None, max_batch: int = 32) -> list[dict[str, Any]]:
        w = self.poll_wait_s if wait_s is None else float(wait_s)
        qs = urllib.parse.urlencode({"worker_id": self.worker_id, "wait_s": f"{w:.2f}", "max_batch": str(max_batch)})
        resp = self._http("GET", f"/worker/poll?{qs}", timeout=w + 30.0)
        cmds = resp.get("cmds")
        if isinstance(cmds, list):
            return [c for c in cmds if isinstance(c, dict)]
        single = resp.get("cmd")
        return [single] if isinstance(single, dict) else []

    def reply(self, cmd_id: str, result: dict[str, Any]) -> None:
        content_type, raw = encode_worker_reply(cmd_id, result)
        self._http("POST", "/worker/reply", raw, content_type=content_type, timeout=60.0)

    def _start_mps_daemons(self) -> None:
        """Start one CUDA MPS daemon per local GPU when ``enable_mps`` is enabled (default)."""
        if not self.enable_mps or self._open_hook is not None or not self.gpus or self._mps_pipes:
            return
        if os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
            ext_pipe = Path(os.environ["CUDA_MPS_PIPE_DIRECTORY"])
            for g in self.gpus:
                self._mps_pipes[g] = ext_pipe
            _log(f"using external CUDA_MPS_PIPE_DIRECTORY={ext_pipe}")
            return
        if shutil.which("nvidia-cuda-mps-control") is None:
            _log("nvidia-cuda-mps-control not found; continuing without CUDA MPS")
            return
        self._gpu_uuids = _gpu_uuids()
        mps_root = self.work_root / "mps"
        for g in sorted(self.gpus):
            pdir = mps_root / f"gpu{g}"
            ldir = mps_root / f"log_gpu{g}"
            try:
                pdir.mkdir(parents=True, exist_ok=True)
                ldir.mkdir(parents=True, exist_ok=True)
                target = self._gpu_uuids.get(g, str(g))
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": target,
                    "CUDA_MPS_PIPE_DIRECTORY": str(pdir),
                    "CUDA_MPS_LOG_DIRECTORY": str(ldir),
                }
                proc = subprocess.Popen(
                    ["nvidia-cuda-mps-control", "-f"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                deadline = time.monotonic() + 15.0
                while not (pdir / "control").exists():
                    if proc.poll() is not None or time.monotonic() > deadline:
                        stop_process(proc, grace=2.0)
                        raise RuntimeError(f"MPS control socket did not appear on GPU {g}")
                    time.sleep(0.2)
                self._mps_pipes[g] = pdir
                self._mps_procs.append(proc)
            except Exception as exc:  # noqa: BLE001
                _log(f"failed to start CUDA MPS on GPU {g} ({exc}); continuing without MPS on GPU {g}")
        if self._mps_pipes:
            _log(f"CUDA MPS active on GPUs {sorted(self._mps_pipes)}")

    def _stop_mps_daemons(self) -> None:
        procs, self._mps_procs = list(self._mps_procs), []
        self._mps_pipes.clear()
        for proc in procs:
            stop_process(proc, grace=3.0)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            slots = list(self._slots.values())
            self._slots.clear()
        for slot_state in slots:
            self._teardown_slot(slot_state)
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._stop_mps_daemons()
        for sess in (self._session, self._local_session):
            if sess is not None:
                with contextlib.suppress(Exception):
                    sess.close()

    def run_forever(self) -> None:
        self._start_mps_daemons()
        backoff = 1.0
        registered = False
        while not self._stop.is_set():
            try:
                if not registered:
                    self.register()
                    registered = True
                    backoff = 1.0
                cmds = self.poll_batch(max_batch=min(64, max(8, self.slot_capacity)))
                for cmd in cmds:
                    cid = str(cmd.get("cmd_id") or "")
                    if cmd.get("op") == "check_cmds":
                        # Run status probes off the bounded slot executor so busy moves never block check_cmds.
                        threading.Thread(
                            target=self._execute_and_reply,
                            args=(cmd,),
                            name=f"worker-probe-{cid[:8]}",
                            daemon=True,
                        ).start()
                        continue
                    if cid:
                        with self._lock:
                            self._inflight_cmds.add(cid)
                    self._executor.submit(self._execute_and_reply, cmd, received_at=time.monotonic())
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    registered = False
                    continue
                _log(f"broker HTTP {exc.code}; retrying in {backoff:.1f}s")
                self._stop.wait(backoff)
                backoff = min(15.0, backoff * 2.0)
            except (OSError, ValueError) as exc:
                _log(f"broker connection error ({exc}); retrying in {backoff:.1f}s")
                registered = False
                self._stop.wait(backoff)
                backoff = min(15.0, backoff * 2.0)

    def _handle_check_cmds(self, slot: int, payload: dict[str, Any]) -> dict[str, Any]:
        """Non-blocking status check for timed-out calls so the broker can release abandoned slots safely."""
        raw_ids = payload.get("cmd_ids")
        wanted = [str(c) for c in raw_ids] if isinstance(raw_ids, list) else []
        with self._lock:
            active = [c for c in wanted if c in self._inflight_cmds]
            state = self._slots.get(slot)
            slot_sim_id = state.sim_id if state is not None else None
        return {"ok": True, "active_cmds": active, "slot_sim_id": slot_sim_id}

    def _execute_and_reply(self, cmd: dict[str, Any], *, received_at: float | None = None) -> None:
        cmd_id = str(cmd.get("cmd_id") or "")
        op = str(cmd.get("op") or "")
        slot = int(cmd.get("slot", 0))
        payload = cmd.get("payload") if isinstance(cmd.get("payload"), dict) else {}
        if cmd_id and op != "check_cmds":
            with self._lock:
                self._inflight_cmds.add(cmd_id)
        try:
            try:
                if op == "open":
                    result = self._handle_open(slot, payload, received_at=received_at)
                elif op == "http":
                    result = self._handle_http(slot, payload)
                elif op == "release":
                    result = self._handle_release(slot, payload)
                elif op == "close":
                    result = self._handle_close(slot, payload)
                elif op == "check_cmds":
                    result = self._handle_check_cmds(slot, payload)
                else:
                    result = {"ok": False, "error": f"unknown worker op: {op}"}
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "infra_error": True}
        finally:
            if cmd_id and op != "check_cmds":
                with self._lock:
                    self._inflight_cmds.discard(cmd_id)
        # Keep trying until the broker drops the command (404) or REPLY_RETRY_S elapses (tracked change).
        reply_deadline = time.monotonic() + REPLY_RETRY_S
        for attempt in itertools.count(1):
            try:
                self.reply(cmd_id, result)
                break
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                    _log(f"reply for {cmd_id} ({op}) returned 404 (broker already closed command); stopping retries")
                    break
                left = reply_deadline - time.monotonic()
                if self._stop.is_set() or left <= 0:
                    _log(f"failed to send reply for {cmd_id} ({op}) after {attempt} attempts: {exc}")
                    break
                self._stop.wait(min(2.0 * attempt, 10.0, max(0.2, left)))

    # ------------------------------------------------------------------
    # Slot command handlers
    # ------------------------------------------------------------------

    def _stage_task(self, work_dir: Path, task_name: str, task_archive_b64: str | None) -> Path:
        task_dir = work_dir / "task"
        task_dir.mkdir(parents=True, exist_ok=True)
        if task_archive_b64:
            raw = base64.b64decode(task_archive_b64)
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as archive:
                archive.extractall(task_dir, filter="data")
            return task_dir
        if not task_name or "/" in task_name or "\\" in task_name or task_name in (".", ".."):
            raise ValueError(f"invalid task_name: {task_name!r}")
        src = (self.dataset_dir / task_name).resolve()
        if not src.is_dir() or self.dataset_dir.resolve() not in src.parents:
            raise FileNotFoundError(f"task directory not found under {self.dataset_dir}: {task_name!r}")
        shutil.copytree(src, task_dir, dirs_exist_ok=True)
        return task_dir

    def _find_suite_runtime(self, task_dir: Path) -> Path | None:
        env_path = os.environ.get("SIM_SUITE_RUNTIME")
        if env_path and Path(env_path).is_file():
            return Path(env_path)
        for cand in (
            task_dir / "suite_runtime.py",
            task_dir / "simulator" / "suite_runtime.py",
            Path("/opt/eai/suite_runtime.py"),
        ):
            if cand.is_file():
                return cand
        return None

    def _wait_spec_ready(
        self,
        port: int,
        sim_token: str,
        process: subprocess.Popen[Any] | None,
        log_path: Path,
        timeout_s: float | None = None,
    ) -> None:
        # Probe unauthenticated /healthz (like the existing simulator pool) so startup readiness
        # never starts the simulator's agent wall-clock timer on /spec.
        url = f"http://127.0.0.1:{port}/healthz"
        headers = {"X-Sim-Token": sim_token} if sim_token else {}
        timeout_s = self.start_timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._stop.is_set():
                raise RuntimeError("worker stopping during simulator startup")
            if process is not None and exit_code(process) is not None:
                tail = ""
                if log_path.is_file():
                    tail = log_path.read_text(errors="replace")[-600:]
                raise RuntimeError(f"simulator exited with {process.returncode} before {url} answered: {tail}")
            try:
                req = urllib.request.Request(url, headers=headers, method="GET")
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                with self._urllib_opener.open(req, timeout=min(2.0, left)) as resp:
                    if 200 <= resp.status < 300:
                        resp.read()
                        return
            except OSError:
                pass
            self._stop.wait(max(0.0, min(0.5, deadline - time.monotonic())))
        raise RuntimeError(f"simulator on 127.0.0.1:{port} did not become ready within {timeout_s:.0f}s")

    def _warm_cache_ready(self) -> bool:
        if self._active_warm_cache is not None and (self._active_warm_cache / ".warm_ready").is_file():
            return True
        if self.warm_cache_dir is not None and (self.warm_cache_dir / ".warm_ready").is_file():
            self._active_warm_cache = self.warm_cache_dir
            return True
        return False

    def _capture_warm_cache(self, work_dir: Path, *, flushed: bool = False, deadline: float | None = None) -> None:
        """Atomically snapshot a booted slot's shader/Kit/OptiX caches into an immutable directory for CoW per-slot seeding."""
        if self.warm_cache_dir is None:
            return
        if not flushed and self._warm_cache_ready():
            return
        if flushed and self._warm_cache_flushed:
            return

        # Cache population is optional. Abort the unpublished snapshot rather than delaying the ready reply.
        def check_budget() -> None:
            if deadline is not None and deadline - time.monotonic() <= 1.0:
                raise RuntimeError("insufficient open time left for cache capture")

        def copy_file(src: str, dst: str) -> str:
            if deadline is None:
                return shutil.copy2(src, dst)
            check_budget()
            with open(src, "rb") as source, open(dst, "wb") as target:
                while chunk := source.read(1024 * 1024):
                    check_budget()
                    target.write(chunk)
            shutil.copystat(src, dst)
            return dst

        shader_src = work_dir / "shader"
        dot_cache_src = work_dir / "home" / ".cache"
        if not shader_src.is_dir():
            # Non-Kit suites (e.g. MuJoCo/LIBERO) have no shader directory; do not serialize subsequent starts.
            self._warm_cache_not_applicable = True
            return
        target_dir = (
            self.warm_cache_dir.with_name(f"{self.warm_cache_dir.name}_flushed") if flushed else self.warm_cache_dir
        )
        tmp_dir = target_dir.with_name(f".{target_dir.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
        try:
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            if dot_cache_src.is_dir():
                db_files: list[tuple[Path, Path]] = []

                def _ignore(_src: str, names: list[str]) -> set[str]:
                    ignored: set[str] = set()
                    for n in names:
                        if n.endswith((".db-shm", ".db-wal", ".lock", ".pid")):
                            ignored.add(n)
                        elif n.endswith(".db"):
                            src_p = Path(_src) / n
                            rel = src_p.relative_to(dot_cache_src)
                            db_files.append((src_p, tmp_dir / "dot_cache" / rel))
                            ignored.add(n)
                    return ignored

                shutil.copytree(
                    dot_cache_src,
                    tmp_dir / "dot_cache",
                    symlinks=True,
                    ignore=_ignore,
                    copy_function=copy_file,
                    ignore_dangling_symlinks=True,
                )
                for src_db, dst_db in db_files:
                    check_budget()
                    dst_db.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=5.0) as src_conn:
                            with sqlite3.connect(str(dst_db)) as dst_conn:
                                src_conn.backup(dst_conn, pages=256, progress=lambda *_: check_budget())
                    except sqlite3.Error:
                        check_budget()
                        with contextlib.suppress(OSError):
                            copy_file(str(src_db), str(dst_db))
            shutil.copytree(
                shader_src, tmp_dir / "shader", symlinks=True, copy_function=copy_file, ignore_dangling_symlinks=True
            )
            check_budget()
            (tmp_dir / ".warm_ready").write_text("ok\n", encoding="utf-8")
            try:
                os.replace(tmp_dir, target_dir)
                self._active_warm_cache = target_dir
                if flushed:
                    self._warm_cache_flushed = True
                _log(f"captured warm Kit/shader cache at {target_dir}")
            except OSError:
                # Another worker/process won the race and created target_dir already.
                if (target_dir / ".warm_ready").is_file():
                    self._active_warm_cache = target_dir
                    if flushed:
                        self._warm_cache_flushed = True
                shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            _log(f"warm cache capture skipped ({exc})")

    def _slot_lock(self, slot: int) -> threading.Lock:
        with self._lock:
            return self._slot_locks.setdefault(slot, threading.Lock())

    def _handle_open(self, slot: int, payload: dict[str, Any], *, received_at: float | None = None) -> dict[str, Any]:
        # The broker starts its clock before the worker receives the command. Leave room for the reply.
        budget = float(payload.get("open_timeout_s") or self.start_timeout_s)
        deadline = (time.monotonic() if received_at is None else received_at) + budget - min(5.0, budget / 10)
        lock = self._slot_lock(slot)
        if not lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return {"ok": False, "error": "slot busy at open deadline", "infra_error": True, "teardown_ok": False}
        try:
            return self._open_slot(slot, payload, deadline=deadline)
        finally:
            lock.release()

    def _open_slot(self, slot: int, payload: dict[str, Any], *, deadline: float) -> dict[str, Any]:
        def remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0 or self._stop.is_set():
                raise TimeoutError("simulator open expired before startup completed")
            return left

        with self._lock:
            existing = self._slots.get(slot)
        if existing is not None:
            return {
                "ok": False,
                "error": f"slot {slot} still belongs to {existing.sim_id}",
                "infra_error": True,
                "teardown_ok": False,
            }

        remaining()
        if self._open_hook is not None:
            state = self._open_hook(slot, payload)
            state.primary_reward = state.primary_reward or _primary_reward(payload)
            with self._lock:
                self._slots[slot] = state
            return {"ok": True, "slot": slot, "sim_id": state.sim_id}

        sim_id = str(payload.get("sim_id") or uuid.uuid4().hex[:12])
        task_name = str(payload.get("task_name") or "")
        task_archive_b64 = payload.get("task_archive_b64")
        parameters = payload.get("parameters") if isinstance(payload.get("parameters"), dict) else None
        # The official robotics tasks' agent_timeout_sec (RoboLab, LIBERO, RoboUniverse, RoboDojo).
        wall_seconds = float(payload.get("wall_seconds") or 3600.0)
        gpu = payload.get("gpu")
        controls = _trial_controls(payload)
        primary_reward = _primary_reward(payload)
        expected_sha = payload.get("simulator_sha256")

        port = self.sim_base_port + slot
        sim_token = secrets.token_hex(24)
        work_dir = self.work_root / f"slot_{slot}" / sim_id
        work_dir.mkdir(parents=True, exist_ok=True)
        data_dir = work_dir / "data"
        verifier_dir = work_dir / "verifier"
        data_dir.mkdir(parents=True, exist_ok=True)
        verifier_dir.mkdir(parents=True, exist_ok=True)

        state: _SlotState | None = None
        try:
            task_dir = self._stage_task(work_dir, task_name, task_archive_b64)
            if expected_sha and _simulator_sha256(task_dir) != expected_sha:
                raise ValueError(f"staged simulator/ is {_simulator_sha256(task_dir)}, not the declared {expected_sha}")
            suite_rt = self._find_suite_runtime(task_dir)
            is_v2a = suite_rt is not None and (task_dir / "simulator").is_dir()

            env = {
                **{k: v for k, v in _task_environ().items() if k != "RCB_STEP_LIMIT"},
                "EAI_PORT": str(port),
                "RCB_PORT": str(port),
                "RCB_BIND_HOST": "127.0.0.1",
                "RCB_SIM_TOKEN": sim_token,
                "RCB_DATA": str(data_dir),
                "RCB_WALL_CLOCK_S": str(int(wall_seconds)),
                "RCB_AGENT_END": "1",
                "RCB_MAX_RESUMES": "0",
                **controls,
            }
            if gpu is not None:
                mps_pipe = self._mps_pipes.get(gpu)
                if mps_pipe is not None:
                    env["CUDA_MPS_PIPE_DIRECTORY"] = str(mps_pipe)
                    env["CUDA_VISIBLE_DEVICES"] = self._gpu_uuids.get(gpu, str(gpu))
                else:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            if parameters:
                env["HARBOR_TASK_PARAMETERS"] = json.dumps(parameters, separators=(",", ":"))

            # Establish cleanup ownership before spawning. A failed boot may still leave a live process group.
            state = _SlotState(
                slot=slot,
                sim_id=sim_id,
                port=port,
                sim_token=sim_token,
                work_dir=work_dir,
                task_dir=task_dir,
                data_dir=data_dir,
                verifier_dir=verifier_dir,
                suite_runtime_path=suite_rt,
                is_v2a=is_v2a,
                graded_in_sandbox=is_v2a and bool(payload.get("graded_in_sandbox")),
                trial_controls=controls,
                primary_reward=primary_reward,
            )
            log_path = work_dir / "simulator.log"
            if is_v2a and suite_rt is not None:
                if not (work_dir / "simulator").exists():
                    shutil.copytree(task_dir / "simulator", work_dir / "simulator")
                cmd = [
                    sys.executable,
                    str(suite_rt),
                    "run-sim",
                    "--work-dir",
                    str(work_dir),
                    "--port",
                    str(port),
                ]
                if parameters:
                    cmd += ["--parameters-json", json.dumps(parameters, separators=(",", ":"))]
                cwd = work_dir
            else:
                start_sh = next(
                    (p for p in (task_dir / "environment" / "start.sh", task_dir / "start.sh") if p.is_file()),
                    None,
                )
                if start_sh is None:
                    raise FileNotFoundError(f"neither suite_runtime.py+simulator/ nor start.sh found in {task_dir}")
                inst_cand = next(
                    (
                        p
                        for p in (
                            task_dir / "environment" / "instance.json",
                            task_dir / "instance.json",
                        )
                        if p.is_file()
                    ),
                    None,
                )
                if inst_cand is not None:
                    env["RCB_INSTANCE"] = str(inst_cand)
                cmd = ["/bin/sh", str(start_sh)]
                cwd = start_sh.parent

            # Serialize only the very first cold Kit boot per worker so it populates the warm shader cache
            # once (~70s) and all subsequent slots seed in ~100ms and boot 4-5x faster without CPU contention.
            seeding_cold = False
            if (
                is_v2a
                and self.warm_cache_dir is not None
                and not self._warm_cache_not_applicable
                and not self._warm_cache_ready()
            ):
                if not self._warm_seed_lock.acquire(timeout=remaining()):
                    raise TimeoutError("open expired waiting for warm cache")
                seeding_cold = True

            try:
                if seeding_cold and (self._warm_cache_ready() or self._warm_cache_not_applicable):
                    self._warm_seed_lock.release()
                    seeding_cold = False
                if is_v2a and self._warm_cache_ready() and self._active_warm_cache is not None:
                    env["SIM_WARM_CACHE_DIR"] = str(self._active_warm_cache)
                if self._start_sem is not None and not self._start_sem.acquire(timeout=remaining()):
                    raise TimeoutError("open expired waiting for startup capacity")
                try:
                    with log_path.open("wb") as log_fh:
                        remaining()  # Do not launch after a late lock acquisition or slow staging.
                        state.process = subprocess.Popen(
                            cmd,
                            cwd=cwd,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=log_fh,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    self._wait_spec_ready(port, sim_token, state.process, log_path, remaining())
                    remaining()
                    if seeding_cold:
                        self._capture_warm_cache(work_dir, deadline=deadline)
                        # A missing or unwritable cache must not serialize every subsequent boot.
                        if not self._warm_cache_ready():
                            self._warm_cache_not_applicable = True
                        remaining()
                finally:
                    if self._start_sem is not None:
                        self._start_sem.release()
            finally:
                if seeding_cold:
                    self._warm_seed_lock.release()

            with self._lock:
                self._slots[slot] = state
            return {"ok": True, "slot": slot, "sim_id": sim_id}
        except Exception as exc:
            if state is None:
                shutil.rmtree(work_dir, ignore_errors=True)
            else:
                try:
                    self._teardown_slot(state, capture_cache=False)
                except Exception:
                    return {
                        "ok": False,
                        "infra_error": True,
                        "teardown_ok": False,
                        "error": f"simulator startup failed ({type(exc).__name__}); awaiting cleanup",
                    }
            raise

    @staticmethod
    def _validate_observation(meta: dict[str, Any], raw: bytes) -> None:
        """Check EAI fields used by clients before a malformed observation can count as a model result."""
        proprio = meta.get("proprio", {})
        if not isinstance(proprio, dict):
            raise ValueError("invalid proprioception metadata")
        now, groups = proprio.get("now", []), proprio.get("groups", {})
        if not isinstance(now, list) or not isinstance(groups, dict):
            raise ValueError("invalid proprioception values or groups")
        for name, entry in groups.items():
            if not isinstance(entry, list) or len(entry) < 2 or any(type(v) is not int or v < 0 for v in entry[:2]):
                raise ValueError("invalid proprioception group range")
            # A missing gripper channel falls back independently to the last confirmed command.
            if "now" in proprio and name != "gripper_cmd" and entry[0] + entry[1] > len(now):
                raise ValueError("proprioception group exceeds the observation")
        cameras = meta.get("cameras", {})
        if not isinstance(cameras, dict) or not all(isinstance(cam, dict) for cam in cameras.values()):
            raise ValueError("invalid camera metadata")
        for cam in cameras.values():
            for key in ("image_size", "resolution"):
                if key in cam:
                    size = cam[key]
                    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
                        raise ValueError("invalid camera size")
        for key in ("clipped", "plan"):
            rows = meta.get(key, [])
            if key == "plan" and rows is None:
                continue
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError("invalid motion metadata")

        # inspect_rcb1_meta has checked the framing. Inspect only descriptors, never copy or decode camera blobs.
        header = json.loads(raw[8 : 8 + int.from_bytes(raw[4:8], "little")])
        for part in header["parts"]:
            name = part.get("name")
            if not isinstance(name, str):
                raise ValueError("invalid part name")
            if not name.startswith(("last/", "last_depth/")):
                continue
            cam = name.split("/", 1)[1]
            if not cam or cam in (".", "..") or "/" in cam or "\\" in cam or "\x00" in cam:
                raise ValueError("invalid camera name")
            if name.startswith("last/") and part.get("kind") == "array":
                shape = part.get("shape")
                if (
                    part.get("dtype") != "uint8"
                    or not isinstance(shape, list)
                    or len(shape) != 3
                    or any(type(v) is not int or v <= 0 for v in shape)
                    or shape[2] != 3
                    or part["len"] != shape[0] * shape[1] * 3
                ):
                    raise ValueError("invalid RGB camera frame")

    def _handle_http(self, slot: int, payload: dict[str, Any]) -> dict[str, Any]:
        """Proxy one pure-EAI HTTP/RCB1 call to ``127.0.0.1:<slot_port>`` under ``_slot_lock(slot)``."""
        with self._slot_lock(slot):
            with self._lock:
                state = self._slots.get(slot)
            if state is None or state.teardown_pending:
                return {"ok": False, "error": f"slot {slot} has no active simulator", "infra_error": True}
            expected_id = payload.get("sim_id")
            if state.sim_id != expected_id:
                return {"ok": False, "error": f"slot {slot} sim_id mismatch", "infra_error": True}
            if state.terminal_http_error is not None:
                return state.terminal_http_error

            def terminal(error: str, code: str = "EAI_PROTOCOL_ERROR") -> dict[str, Any]:
                state.terminal_http_error = {"ok": False, "error": error, "infra_error": True, "error_code": code}
                return state.terminal_http_error

            raw_path = str(payload.get("path") or "/")
            if not is_safe_http_subpath(raw_path):
                return {"ok": False, "error": f"invalid simulator path: {raw_path!r}", "infra_error": False}
            query = str(payload.get("query") or "")
            url = f"http://127.0.0.1:{state.port}{raw_path}" + (f"?{query}" if query else "")
            method = str(payload.get("method") or "GET").upper()
            in_headers = payload.get("headers") if isinstance(payload.get("headers"), dict) else {}
            req_headers = {str(k): str(v) for k, v in in_headers.items() if str(k).lower() in _FORWARDED_REQ_HEADERS}
            req_headers["Accept-Encoding"] = "identity"
            if state.sim_token:
                req_headers["X-Sim-Token"] = state.sim_token
            req_body = base64.b64decode(str(payload.get("body_b64") or ""))
            want_enc, want_q = parse_image_encoding_header(
                next((str(v) for k, v in in_headers.items() if str(k).lower() == IMAGE_ENCODING_HEADER.lower()), None)
            )
            try:
                if self._local_session is not None:
                    resp = self._local_session.request(
                        method,
                        url,
                        data=req_body if (req_body and method in ("POST", "PUT", "PATCH", "DELETE")) else None,
                        headers=req_headers,
                        timeout=MAX_MOVE_TIMEOUT_S,
                        allow_redirects=False,
                    )
                    status = int(resp.status_code)
                    resp_body = resp.content
                    raw_resp_hdrs = dict(resp.headers)
                else:
                    req = urllib.request.Request(
                        url,
                        data=req_body if (req_body and method in ("POST", "PUT", "PATCH", "DELETE")) else None,
                        headers=req_headers,
                        method=method,
                    )
                    try:
                        with self._urllib_opener.open(req, timeout=MAX_MOVE_TIMEOUT_S) as resp:
                            status = int(resp.status)
                            resp_body = resp.read()
                            raw_resp_hdrs = dict(resp.headers)
                    except urllib.error.HTTPError as exc:
                        status = int(exc.code)
                        resp_body = exc.read()
                        raw_resp_hdrs = dict(exc.headers or {})
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "error": f"simulator transport error: {type(exc).__name__}: {exc}",
                    "infra_error": True,
                    "simulator_disconnect": True,
                }

            # Classify simulator faults identically to tracked change before returning raw bytes over SPW1.
            if status == 500 and raw_path in ("/observe", "/submit", "/finish"):
                return {
                    "ok": False,
                    "error": f"simulator HTTP 500 on {raw_path}",
                    "infra_error": True,
                    "simulator_call_error": True,
                }
            if status in (401, 403) or status >= 500 or 300 <= status < 400:
                return terminal(f"simulator HTTP {status}")
            resp_headers = {
                str(k): str(v) for k, v in raw_resp_hdrs.items() if str(k).lower() in _FORWARDED_RESP_HEADERS
            }
            resp_ctype = (
                next((v for k, v in resp_headers.items() if k.lower() == "content-type"), "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            if status == 200 and raw_path in ("/observe", "/submit", "/finish"):
                # An RCB1 request still requires an RCB1 answer if the simulator drops the response headers.
                framed = raw_path != "/finish" and (
                    resp_ctype == "application/x-rcb1" or resp_body[:4] == b"RCB1" or req_body[:4] == b"RCB1"
                )
                try:
                    if framed:
                        meta, valid = inspect_rcb1_meta(resp_body)
                        if not valid or meta is None:
                            return terminal("invalid simulator RCB1 response")
                    else:
                        meta = json.loads(resp_body)
                        if not isinstance(meta, dict):
                            return terminal("invalid simulator JSON response")
                    if meta.get("infra_error", 0) != 0:
                        return terminal("simulator reported infra_error", "EAI_INFRA_ERROR")
                    if framed:
                        self._validate_observation(meta, resp_body)
                except (ValueError, RecursionError) as exc:
                    return terminal(f"invalid simulator response on {raw_path}: {exc}")
                if framed and want_enc == "jpeg":
                    resp_body = transcode_rcb1_bytes_to_jpeg(resp_body, quality=want_q)
            return {
                "ok": True,
                "status": status,
                "headers": resp_headers,
                "_body_bytes": resp_body,
            }

    _MAX_REPLY_BYTES = 60 * 1024 * 1024  # keep below broker's 64 MiB MAX_BODY_BYTES even after JSON framing
    # Optional evidence omitted to fit that limit, one tier at a time: videos first, then images, then trajectories.
    _MEDIA_TIERS = ((".mp4", ".webm", ".avi", ".mov", ".mkv", ".gif"), (".png", ".jpg", ".jpeg"), (".npz",))

    @staticmethod
    def _reply_size(result: dict[str, Any]) -> int:
        """The size of the body ``reply()`` posts for ``result`` (a cmd_id is 32 hex characters)."""
        return len(json.dumps({"cmd_id": "0" * 32, "result": {"ok": True, "result": result}}).encode("utf-8"))

    @staticmethod
    def _strip_media_from_tar_b64(tar_b64: str, suffixes: tuple[str, ...]) -> tuple[str, list[str]]:
        """Re-pack a base64 tar archive without its members ending in ``suffixes``; every other file is kept."""
        omitted: list[str] = []
        out_buf = io.BytesIO()
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(tar_b64)), mode="r:*") as src_tf:
            with tarfile.open(fileobj=out_buf, mode="w:xz") as dst_tf:
                for member in src_tf.getmembers():
                    if member.isfile() and member.name.lower().endswith(suffixes):
                        omitted.append(Path(member.name).name)
                        continue
                    dst_tf.addfile(member, src_tf.extractfile(member) if member.isfile() else None)
        return base64.b64encode(out_buf.getvalue()).decode("ascii"), omitted

    @classmethod
    def _fit_release_result_budget(cls, result: dict[str, Any], max_bytes: int | None = None) -> dict[str, Any]:
        """Keep a release reply within the broker's body limit by omitting optional media, never the grade."""
        budget = cls._MAX_REPLY_BYTES if max_bytes is None else max_bytes
        if cls._reply_size(result) <= budget:
            return result
        trimmed = copy.deepcopy(result)
        vfiles = trimmed.get("verifier_files") if isinstance(trimmed.get("verifier_files"), dict) else {}
        omitted: list[str] = []
        reason = "exceeded broker reply size limit"
        verifier = trimmed.get("verifier")

        def record_omissions() -> None:
            if omitted:
                target = trimmed
                if isinstance(verifier, dict):
                    if not isinstance(verifier.get("pool_meta.json"), dict):
                        verifier["pool_meta.json"] = {}
                    target = verifier["pool_meta.json"]
                target["media_omitted"] = sorted(set(omitted))[:200]
                target["media_omitted_reason"] = reason

        for suffixes in cls._MEDIA_TIERS:
            if cls._reply_size(trimmed) <= budget:
                break
            for holder, key in ((trimmed, "artifacts_tar_xz_b64"), (vfiles, "artifacts.tar.xz")):
                if isinstance(holder.get(key), str) and holder[key]:
                    try:
                        holder[key], dropped = cls._strip_media_from_tar_b64(holder[key], suffixes)
                    except (tarfile.TarError, OSError, EOFError, ValueError):
                        continue
                    omitted.extend(dropped)
            for name in [n for n in vfiles if n.lower().endswith(suffixes)]:
                del vfiles[name]
                omitted.append(name)

            record_omissions()

        if cls._reply_size(trimmed) > budget and isinstance(verifier, dict):
            trimmed = {
                "verifier": {
                    "reward.json": verifier.get("reward.json"),
                    "pool_meta.json": {"media_omitted_reason": reason},
                },
                "verifier_files": {},
            }
            if cls._reply_size(trimmed) > budget:
                trimmed["verifier"].pop("pool_meta.json")
        if cls._reply_size(trimmed) > budget:
            infra = {"reward": 0.0, "infra_error": 1}
            return (
                {"verifier": {"reward.json": infra}, "verifier_files": {}}
                if isinstance(verifier, dict)
                else {
                    "finalize_rc": 1,
                    "has_final": False,
                    "infra_error": 1,
                    "artifacts_tar_xz_b64": "",
                    "error": f"release result {reason}",
                }
            )
        return trimmed

    def _grade_slot(self, state: _SlotState, timeout_s: float) -> dict[str, Any]:
        """The release's result (sandbox-graded ``finalize-sim`` payload or worker-side official grader verdict)."""
        if self._release_hook is not None:
            result = self._release_hook(state, timeout_s)
            out = result if state.graded_in_sandbox else _harbor_verifier(result)
            return self._fit_release_result_budget(out)
        if state.graded_in_sandbox and state.suite_runtime_path is not None:
            return self._fit_release_result_budget(self._finalize_payload(state, timeout_s))
        return self._fit_release_result_budget(_harbor_verifier(self._grade_slot_raw(state, timeout_s)))

    def _finalize_payload(self, state: _SlotState, timeout_s: float) -> dict[str, Any]:
        """Run and validate ``suite_runtime.py finalize-sim`` once using the shared ``invalid_native_reason`` helper."""
        assert state.suite_runtime_path is not None
        proc = subprocess.run(
            [
                sys.executable,
                str(state.suite_runtime_path),
                "finalize-sim",
                "--work-dir",
                str(state.work_dir),
                "--port",
                str(state.port),
            ],
            cwd=state.work_dir,
            env={**_task_environ(), "RCB_SIM_TOKEN": state.sim_token, **state.trial_controls},
            capture_output=True,
            text=True,
            timeout=max(0.1, timeout_s),
            check=False,
        )
        lines = proc.stdout.strip().splitlines()
        try:
            payload = json.loads(lines[-1]) if lines else None
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            out = _invalid_release({}, "finalize-sim produced unreadable output", rc=proc.returncode)
            return {**out, "raw_stdout": proc.stdout[-1000:]}
        invalid_reason = invalid_native_reason(payload)
        if proc.returncode == 0 and invalid_reason is None:
            return payload
        printed_rc = payload.get("finalize_rc")
        flags = {k: payload.get(k) for k in ("finalize_rc", "infra_error", "has_final", "ok")}
        rc = proc.returncode or (printed_rc if type(printed_rc) is int else 0)
        return _invalid_release(payload, f"finalize-sim failed: exit {proc.returncode}, {flags}", rc=rc)

    def _detect_primary_reward(self, state: _SlotState) -> str | None:
        if state.primary_reward:
            return state.primary_reward
        task_toml = state.task_dir / "task.toml"
        if not task_toml.is_file():
            return None
        try:
            import tomllib

            cfg = tomllib.loads(task_toml.read_text(encoding="utf-8"))
            meta = cfg.get("metadata") if isinstance(cfg.get("metadata"), dict) else {}
            sp = meta.get("simulator_pool") if isinstance(meta.get("simulator_pool"), dict) else {}
            ver = cfg.get("verifier") if isinstance(cfg.get("verifier"), dict) else {}
            for src in (meta, sp, ver):
                val = src.get("primary_reward")
                if isinstance(val, str) and val.strip() and val.strip() != "infra_error":
                    return val.strip()
        except Exception:  # noqa: BLE001
            pass
        return None

    @staticmethod
    def _is_valid_reward_doc(doc: Any, *, primary_reward: str | None = None) -> bool:
        if not isinstance(doc, dict) or not doc:
            return False
        for val in doc.values():
            if isinstance(val, float) and not math.isfinite(val):
                return False
        raw_infra = doc.get("infra_error")
        if raw_infra is not None:
            if not (isinstance(raw_infra, bool) or (isinstance(raw_infra, (int, float)) and math.isfinite(raw_infra))):
                return False
            if bool(raw_infra):
                return True
        for key in ("reward", "score"):
            if key in doc:
                val = doc[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    return False
        if "success" in doc:
            s_val = doc["success"]
            if not (isinstance(s_val, bool) or (isinstance(s_val, (int, float)) and s_val in (0, 1))):
                return False
        if primary_reward and primary_reward != "reward":
            if primary_reward not in doc:
                return False
            pval = doc[primary_reward]
            return isinstance(pval, (bool, int, float))
        return any(k in doc for k in ("reward", "success", "score"))

    def _detect_suite_name(self, state: _SlotState, suite_hint: Any = None) -> str:
        if isinstance(suite_hint, str) and suite_hint.strip():
            return suite_hint.strip().lower()
        task_toml = state.task_dir / "task.toml"
        if task_toml.is_file():
            try:
                import tomllib

                meta = tomllib.loads(task_toml.read_text(encoding="utf-8")).get("metadata") or {}
                sp = meta.get("simulator_pool") if isinstance(meta, dict) else None
                if isinstance(sp, dict):
                    for key in ("suite", "worker_group"):
                        val = sp.get(key)
                        if isinstance(val, str) and val.strip():
                            return val.strip().lower()
            except Exception:  # noqa: BLE001
                pass
        return (self.worker_group or "").strip().lower()

    def _resolve_official_graders(
        self, state: _SlotState, suite_hint: Any = None
    ) -> tuple[Path | None, Path | None, bool]:
        robotics_root = Path(__file__).resolve().parents[2] / "harbor" / "robotics"
        suite = self._detect_suite_name(state, suite_hint)

        grader: Path | None = None
        if (state.task_dir / "tests" / "grade.py").is_file():
            grader = state.task_dir / "tests" / "grade.py"
        elif suite and (robotics_root / "suites" / suite / "grade.py").is_file():
            grader = robotics_root / "suites" / suite / "grade.py"
        elif (robotics_root / "templates" / "grade.py").is_file():
            grader = robotics_root / "templates" / "grade.py"

        receipt: Path | None = None
        for candidate in (
            state.task_dir / "tests" / "receipt.py",
            robotics_root / "suites" / suite / "verified" / "receipt.py" if suite else Path("/nonexistent"),
            robotics_root / "suites" / suite / "receipt.py" if suite else Path("/nonexistent"),
        ):
            if candidate.is_file():
                receipt = candidate
                break
        test_sh = state.task_dir / "tests" / "test.sh"
        required = suite in _RECEIPT_SUITES or (
            test_sh.is_file() and "receipt.py" in test_sh.read_text(errors="replace")
        )
        return grader, receipt, required

    def _read_verifier_outputs(
        self,
        state: _SlotState,
        *,
        proc_rc: int = 0,
        extra_files: dict[str, str] | None = None,
        skip_media_copies: bool = False,
    ) -> dict[str, Any]:
        verifier: dict[str, Any] = {}
        verifier_files: dict[str, str] = dict(extra_files or {})
        reward_json_path = state.verifier_dir / "reward.json"
        primary_reward = self._detect_primary_reward(state)
        if reward_json_path.is_file():
            try:
                parsed = json.loads(reward_json_path.read_text(encoding="utf-8"))
                if not self._is_valid_reward_doc(parsed, primary_reward=primary_reward):
                    raise ValueError("reward.json must contain a finite verdict/score metric or infra_error")
                verifier["reward.json"] = parsed
            except (OSError, ValueError):
                verifier["reward.json"] = {"reward": 0.0, "infra_error": 1, "error": "invalid reward.json"}
        archived_evidence = {
            "final.json",
            "episode.json",
            "live.mp4",
            "live.last.png",
            "trajectory.npz",
            "episode.jsonl",
            "control_actions.json",
            "progress.json",
            "rollout_all_cameras.mp4",
        }
        for fpath in sorted(state.verifier_dir.iterdir()):
            if not fpath.is_file() or fpath.name == "reward.json":
                continue
            if skip_media_copies and fpath.name in archived_evidence:
                continue
            verifier_files[fpath.name] = base64.b64encode(fpath.read_bytes()).decode("ascii")
        if "reward.json" not in verifier:
            verifier["reward.json"] = {
                "reward": 0.0,
                "infra_error": 1,
                "test_rc": proc_rc,
                "error": "missing reward.json",
            }
        return {"verifier": verifier, "verifier_files": verifier_files}

    def _grader_env(self, state: _SlotState) -> dict[str, str]:
        inst_dir = next(
            (
                d
                for d in (
                    state.work_dir / "srv",
                    state.task_dir / "simulator",
                    state.task_dir / "environment",
                    state.task_dir,
                )
                if (d / "instance.json").is_file()
            ),
            state.task_dir,
        )
        return {
            **_task_environ(),
            "EAI_PORT": str(state.port),
            "RCB_PORT": str(state.port),
            "RCB_SIM_TOKEN": state.sim_token,
            "RCB_DATA": str(state.data_dir),
            "RCB_INSTANCE": str(inst_dir / "instance.json"),
            "RCB_VERIFIER_LOG_DIR": str(state.verifier_dir),
            "HARBOR_VERIFIER_DIR": str(state.verifier_dir),
            "VERIFIER_LOGS_DIR": str(state.verifier_dir),
            "AA_PORT": str(state.port),
            "AA_EPISODE_DIR": str(state.data_dir),
            "AA_VERIFIER_DIR": str(state.verifier_dir),
            "AA_TASK_DIR": str(inst_dir),
        }

    def _run_official_grader(
        self,
        state: _SlotState,
        grader: Path | None,
        receipt: Path | None,
        deadline: float,
        *,
        receipt_required: bool = False,
        extra_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        skip_media = bool(extra_files and "artifacts.tar.xz" in extra_files)
        missing = (
            "official grader" if grader is None else "required receipt.py" if receipt_required and not receipt else ""
        )
        if missing:
            return {
                "verifier": {"reward.json": {"reward": 0.0, "infra_error": 1, "error": f"no {missing} available"}},
                "verifier_files": dict(extra_files or {}),
            }
        env = self._grader_env(state)
        rem = deadline - time.monotonic()
        if rem <= 0:
            return {
                "verifier": {"reward.json": {"reward": 0.0, "infra_error": 1, "error": "grading deadline exceeded"}},
                "verifier_files": dict(extra_files or {}),
            }
        proc = subprocess.run(
            [sys.executable, str(grader)],
            cwd=state.work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=max(0.1, rem),
            check=False,
        )
        if time.monotonic() > deadline:
            return {
                "verifier": {"reward.json": {"reward": 0.0, "infra_error": 1, "error": "grading deadline exceeded"}},
                "verifier_files": dict(extra_files or {}),
            }
        if proc.returncode != 0:
            return {
                "verifier": {
                    "reward.json": {
                        "reward": 0.0,
                        "infra_error": 1,
                        "grader_error": 1,
                        "test_rc": proc.returncode,
                        "error": "official grade.py failed",
                    }
                },
                "verifier_files": dict(extra_files or {}),
            }
        if receipt is not None:
            rem_receipt = deadline - time.monotonic()
            if rem_receipt <= 0:
                return {
                    "verifier": {
                        "reward.json": {"reward": 0.0, "infra_error": 1, "error": "receipt grading deadline exceeded"}
                    },
                    "verifier_files": dict(extra_files or {}),
                }
            rproc = subprocess.run(
                [sys.executable, str(receipt)],
                cwd=state.work_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=max(0.1, rem_receipt),
                check=False,
            )
            if time.monotonic() > deadline:
                return {
                    "verifier": {
                        "reward.json": {"reward": 0.0, "infra_error": 1, "error": "receipt grading deadline exceeded"}
                    },
                    "verifier_files": dict(extra_files or {}),
                }
            if rproc.returncode != 0:
                return {
                    "verifier": {
                        "reward.json": {
                            "reward": 0.0,
                            "infra_error": 1,
                            "grader_error": 1,
                            "test_rc": rproc.returncode,
                            "error": "official receipt.py validation failed",
                        }
                    },
                    "verifier_files": dict(extra_files or {}),
                }
        return self._read_verifier_outputs(
            state, proc_rc=proc.returncode, extra_files=extra_files, skip_media_copies=skip_media
        )

    def _grade_slot_raw(self, state: _SlotState, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + max(10.0, timeout_s)
        if state.is_v2a and state.suite_runtime_path is not None:
            fin_payload = self._finalize_payload(state, max(0.1, deadline - time.monotonic()))
            finalize_rc = int(fin_payload.get("finalize_rc") or 0)
            artifacts_b64 = fin_payload.get("artifacts_tar_xz_b64")
            extra_files = {"artifacts.tar.xz": str(artifacts_b64)} if artifacts_b64 else None
            if finalize_rc != 0 or bool(fin_payload.get("infra_error")) or fin_payload.get("has_final") is False:
                return {
                    "verifier": {
                        "reward.json": {
                            "reward": 0.0,
                            "infra_error": 1,
                            "suite": fin_payload.get("suite"),
                            "finalize_rc": finalize_rc,
                            "error": str(fin_payload.get("error") or "missing or unreadable finalize-sim verdict"),
                        }
                    },
                    "verifier_files": dict(extra_files or {}),
                }
            if (
                artifacts_b64
                and not (state.data_dir / "final.json").is_file()
                and not (state.data_dir / "episode.json").is_file()
            ):
                try:
                    raw_tar = base64.b64decode(str(artifacts_b64))
                    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:*") as tf:
                        tf.extractall(state.data_dir, filter="data")
                except Exception:  # noqa: BLE001
                    return {
                        "verifier": {
                            "reward.json": {
                                "reward": 0.0,
                                "infra_error": 1,
                                "suite": fin_payload.get("suite"),
                                "finalize_rc": finalize_rc,
                                "error": "corrupt finalize-sim artifacts archive",
                            }
                        },
                        "verifier_files": dict(extra_files or {}),
                    }
            grader, receipt, required = self._resolve_official_graders(state, fin_payload.get("suite"))
            return self._run_official_grader(
                state, grader, receipt, deadline, receipt_required=required, extra_files=extra_files
            )

        script = next(
            (
                p
                for p in (
                    state.task_dir / "tests" / "test.sh",
                    state.task_dir / "collect.sh",
                    state.task_dir / "test.sh",
                )
                if p.is_file()
            ),
            None,
        )
        if script is not None:
            rem_script = deadline - time.monotonic()
            if rem_script <= 0:
                return {
                    "verifier": {
                        "reward.json": {"reward": 0.0, "infra_error": 1, "error": "grading deadline exceeded"}
                    },
                    "verifier_files": {},
                }
            proc = subprocess.run(
                ["/bin/sh", str(script)],
                cwd=script.parent,
                env=self._grader_env(state),
                capture_output=True,
                text=True,
                timeout=max(0.1, rem_script),
                check=False,
            )
            if proc.returncode != 0:
                return {
                    "verifier": {
                        "reward.json": {
                            "reward": 0.0,
                            "infra_error": 1,
                            "grader_error": 1,
                            "test_rc": proc.returncode,
                            "error": f"{script.name} exited with {proc.returncode}",
                        }
                    },
                    "verifier_files": {},
                }
            return self._read_verifier_outputs(state, proc_rc=proc.returncode)

        grader, receipt, required = self._resolve_official_graders(state)
        return self._run_official_grader(state, grader, receipt, deadline, receipt_required=required)

    def _teardown_slot(self, state: _SlotState, *, capture_cache: bool = True) -> None:
        if state.process is not None:
            try:
                stop_process(state.process)
                if state.process.poll() is None:
                    raise RuntimeError("simulator process did not stop")
                if _group_runs(state.process.pid):
                    raise RuntimeError("simulator group still present")
            except Exception:
                with self._lock:
                    state.teardown_pending = True
                    self._slots.setdefault(state.slot, state)
                raise
            state.process = None
            if (
                capture_cache
                and state.is_v2a
                and self.warm_cache_dir is not None
                and not self._warm_cache_flushed
                and not self._warm_cache_not_applicable
            ):
                with self._warm_seed_lock:
                    if not self._warm_cache_flushed and not self._warm_cache_not_applicable:
                        self._capture_warm_cache(state.work_dir, flushed=True)
        shutil.rmtree(state.work_dir, ignore_errors=True)

    def _take_slot(
        self, slot: int, payload: dict[str, Any], *, close: bool = False
    ) -> tuple[_SlotState | None, str | None]:
        expected = payload.get("sim_id")
        with self._lock:
            state = self._slots.get(slot)
            if state is None:
                return None, None
            if state.sim_id != expected:
                return None, f"slot {slot} now serves {state.sim_id}, not {expected}"
            if state.teardown_pending and not close:
                return None, f"slot {slot} still needs cleanup for {state.sim_id}"
            del self._slots[slot]
            return state, None

    @staticmethod
    def _terminal_call_outcome(state: _SlotState, result: dict[str, Any]) -> str | None:
        if not state.graded_in_sandbox:
            reward = result.get("verifier", {}).get("reward.json", {})
            if reward.get("finalized") != 1 or reward.get("infra_error"):
                return None
            if reward.get("success") == 1:
                return "success"
            if reward.get("success") == 0 and not reward.get("reward"):
                if reward.get("sim_crashed_on_call") == 1:
                    return "sim_crashed_on_call"
                if reward.get("sim_error") == 1:
                    return "error"
            return None
        if not result.get("has_final") or result.get("infra_error"):
            return None
        aa = result.get("suite") == "aa_robotics"
        try:
            final = json.loads((state.data_dir / ("episode.json" if aa else "final.json")).read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(final, dict) or final.get("infra_error"):
            return None
        if aa:
            return "success" if final.get("solved") is True and final.get("reason") == "success" else None
        if final.get("finalized") != 1:
            return None
        if final.get("reason") == "error":
            return "error"
        if final.get("success") == 1:
            return "success"
        if (
            final.get("reason") == "sim_crashed_on_call"
            and not final.get("success")
            and not result.get("final_success")
        ):
            return "sim_crashed_on_call"
        return None

    def _handle_release(self, slot: int, payload: dict[str, Any]) -> dict[str, Any]:
        with self._slot_lock(slot):
            state, mismatch = self._take_slot(slot, payload)
            if mismatch is not None:
                return {"ok": False, "error": mismatch, "infra_error": True, "result": None}
            if state is None:
                return {"ok": True, "result": None}
            timeout_s = float(payload.get("on_release_timeout") or 600.0)
            try:
                grade_result = self._grade_slot(state, timeout_s)
                reply: dict[str, Any] = {"ok": True, "result": grade_result}
                outcome = self._terminal_call_outcome(state, grade_result)
                if outcome == "sim_crashed_on_call":
                    reply["sim_crashed_on_call"] = True
                elif outcome in ("error", "success"):
                    reply["simulator_call_resolved"] = True
            except Exception as exc:  # noqa: BLE001
                reply = {
                    "ok": False,
                    "error": f"release grading failed: {type(exc).__name__}: {exc}",
                    "result": {
                        "verifier": {"reward.json": {"reward": 0.0, "infra_error": 1, "error": str(exc)[:400]}},
                        "verifier_files": {},
                    },
                }
            # A failed stop quarantines the slot. It cannot replace an already computed verdict.
            try:
                self._teardown_slot(state)
            except Exception as exc:  # noqa: BLE001
                reply["teardown_ok"] = False
                _log(f"slot {slot} teardown failed ({type(exc).__name__}); awaiting close")
            else:
                reply["teardown_ok"] = True
            return reply

    def _handle_close(self, slot: int, payload: dict[str, Any]) -> dict[str, Any]:
        with self._slot_lock(slot):
            state, mismatch = self._take_slot(slot, payload, close=True)
            if mismatch is not None:
                return {"ok": False, "error": mismatch, "infra_error": True, "result": None}
            if state is not None:
                self._teardown_slot(state)
            return {"ok": True, "result": None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Outbound reverse-poll protocol-agnostic EAI 3.0 GPU Worker")
    parser.add_argument("--broker-url", default=os.environ.get("SIM_BROKER_URL", ""))
    parser.add_argument("--token", default=os.environ.get("SIM_BROKER_TOKEN") or None)
    parser.add_argument("--worker-id", default=os.environ.get("SIM_WORKER_ID") or None)
    parser.add_argument("--worker-group", default=os.environ.get("SIM_WORKER_GROUP", ""))
    parser.add_argument("--slots", type=int, default=int(os.environ.get("SIM_SLOTS", "1")))
    parser.add_argument("--sim-base-port", type=int, default=int(os.environ.get("SIM_BASE_PORT", "8100")))
    parser.add_argument("--work-root", default=os.environ.get("SIM_WORK_ROOT", "/tmp/simpool_slots"))
    parser.add_argument("--dataset-dir", default=os.environ.get("SIM_DATASET_DIR", "/work/dataset"))
    parser.add_argument("--poll-wait-s", type=float, default=float(os.environ.get("SIM_POLL_WAIT_S", "20")))
    parser.add_argument("--start-timeout-s", type=float, default=float(os.environ.get("SIM_START_TIMEOUT_S", "600")))
    parser.add_argument(
        "--starts-at-once",
        type=int,
        default=int(os.environ.get("SIM_STARTS_AT_ONCE", "4")),
        help="Cap simultaneous simulator boots per worker (default: 4; 0 = unlimited; prevents startup thundering-herd SIGSEGV)",
    )
    parser.add_argument(
        "--no-mps",
        action="store_true",
        default=os.environ.get("SIM_ENABLE_MPS", "1").strip().lower() in ("0", "false", "no", "off"),
        help="Disable automatic per-GPU CUDA MPS daemon startup (enabled by default; override with SIM_ENABLE_MPS=0)",
    )
    parser.add_argument(
        "--cpu-memory-mib",
        type=int,
        default=int(os.environ["SIM_CPU_MEMORY_MIB"]) if os.environ.get("SIM_CPU_MEMORY_MIB") else None,
        help="Override the detected CPU memory (MiB) the slots share",
    )
    args = parser.parse_args(argv)

    if not args.broker_url:
        print("sim-worker: SIM_BROKER_URL / --broker-url is required", file=sys.stderr)
        return 2

    worker = SimWorker(
        broker_url=args.broker_url,
        token=args.token,
        worker_id=args.worker_id,
        worker_group=args.worker_group,
        slot_capacity=args.slots,
        sim_base_port=args.sim_base_port,
        work_root=args.work_root,
        dataset_dir=args.dataset_dir,
        poll_wait_s=args.poll_wait_s,
        start_timeout_s=args.start_timeout_s,
        max_concurrent_starts=args.starts_at_once,
        enable_mps=not args.no_mps,
        cpu_memory_mib=args.cpu_memory_mib,
    )
    _log(
        f"starting worker {worker.worker_id} (group={worker.worker_group!r}, slots={worker.slot_capacity}, "
        f"broker={worker.broker_url})"
    )
    try:
        worker.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

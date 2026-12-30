# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Render and submit the Slurm jobs of a scoring run.

The sbatch template (``cluster_score.sbatch.tmpl``) is filled from :class:`SlurmSettings`, which holds everything that
differs between clusters, accounts and users: partitions, account, QoS, container image and mounts, the repository
checkout visible inside the job, the SSH login host and the output root. Nothing here is specific to one person or site.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

TEMPLATE = Path(__file__).with_name("cluster_score.sbatch.tmpl")
# sacct states after which a job will not run again.
TERMINAL_STATES = frozenset(
    {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}
)
# exit codes that say nothing about whether Slurm took the job: 124 is a timed-out call, 255 a failed ssh session
UNCERTAIN_EXIT_CODES = frozenset({124, 255})
# A negative code is Python's report of a process ended by a signal (-15 = SIGTERM); 128 + n is how a shell reports it
# (143). sbatch itself exits with 1 on an error, so codes from 128 up mean the call was cut short, not refused.
SIGNAL_EXIT_FLOOR = 128
# sbatch exits 1 both when Slurm rejects a job and when the controller goes quiet mid-submission (the job may be queued
# already), so the exit code cannot tell them apart; only the message can. A reply is a refusal only when it says so in
# one of these known rejection messages (checked case-insensitively) and shows no sign of a lost connection.
KNOWN_REJECTIONS = re.compile(
    r"invalid partition|invalid account|invalid qos|invalid generic resource|invalid job dependency|"
    r"job violates accounting/qos policy|assocmax\w*limit|requested node configuration is not available|"
    r"requested time limit is invalid|time limit specified is invalid|more processors requested than permitted|"
    r"unable to open file|no partition specified or system default partition",
    re.IGNORECASE,
)
LOST_CONNECTION = re.compile(
    r"timed out|unable to contact|zero bytes|connect|slurm_persist|socket|broken pipe|unexpected end|"
    r"temporarily unavailable|try again",
    re.IGNORECASE,
)
Runner = Callable[[Sequence[str], str | None], "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class SlurmSettings:
    """Cluster-specific arguments; ``partition``, ``account`` and ``repo_root`` are required."""

    partition: str  # CPU partition for the counting and headline phases
    account: str
    repo_root: str  # the the internal repository checkout as the job sees it (shared filesystem)
    gpu_partition: str | None = None  # decode phase (only with --decode-command)
    qos: str | None = None
    time_limit: str = "04:00:00"
    cpus: int = 16
    gpus: int = 4
    python: str = "python3"
    container_image: str | None = None  # pyxis/enroot image; None runs on the node directly
    container_mounts: str | None = None
    job_prefix: str = "radar_kpi_score"
    extra_sbatch: tuple[str, ...] = ()  # raw extra ``#SBATCH`` option lines, e.g. ``--wckey=...``
    ssh_host: str | None = None  # submit through ``ssh HOST bash -s`` (login shells that are not bash)
    node_cap_command: str | None = None  # run before every submission; a non-zero exit refuses it


@dataclass(frozen=True)
class JobSpec:
    """One Slurm job: a phase of one unit (or the final headline)."""

    name: str
    phase: str  # decode | counts | headline
    argv: tuple[str, ...]  # arguments after ``python -m <cluster_score>``
    gpu: bool = False
    after: tuple[str, ...] = field(default=())  # job ids that must finish OK first


def time_limit_seconds(limit: str) -> int:
    """Seconds in a Slurm ``--time`` value: ``M``, ``M:S``, ``H:M:S``, ``D-H``, ``D-H:M`` or ``D-H:M:S``."""
    days_text, dash, rest = limit.partition("-")
    try:
        if dash:
            days, fields = int(days_text), [int(x) for x in rest.split(":")]
            if not 1 <= len(fields) <= 3:
                raise ValueError(limit)
            hours, minutes, seconds = (fields + [0, 0])[:3]
        else:
            days, fields = 0, [int(x) for x in limit.split(":")]
            if not 1 <= len(fields) <= 3:
                raise ValueError(limit)
            hours, minutes, seconds = ([0] * (3 - len(fields)) + fields) if len(fields) > 1 else (0, fields[0], 0)
    except ValueError:
        raise ValueError(f"cannot read the Slurm time limit {limit!r}") from None
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def module_name() -> str:
    return __package__ or "cosmos_framework.tools.tokenizer.radar.cluster_score"


def run_command(job: JobSpec, settings: SlurmSettings) -> str:
    """The shell command the job runs (inside the container when one is configured)."""
    inner = (
        f"cd {shlex.quote(settings.repo_root)} && PYTHONPATH={shlex.quote(settings.repo_root)} "
        f"{shlex.quote(settings.python)} -u -m {module_name()} {shlex.join(job.argv)}"
    )
    if settings.container_image is None:
        return inner
    srun = ["srun", f"--container-image={settings.container_image}", "--no-container-mount-home"]
    if settings.container_mounts:
        srun.append(f"--container-mounts={settings.container_mounts}")
    return f"{shlex.join(srun)} bash -c {shlex.quote(inner)}"


def render_sbatch(job: JobSpec, settings: SlurmSettings, log_dir: Path) -> str:
    """The sbatch script of ``job``; every placeholder is filled or this raises."""
    if job.gpu and not settings.gpu_partition:
        raise ValueError("a decode job needs a GPU partition (--gpu-partition)")
    partition = settings.gpu_partition if job.gpu else settings.partition
    extra = [f"#SBATCH --qos={settings.qos}"] if settings.qos and not job.gpu else []
    if job.gpu:
        extra += [f"#SBATCH --gres=gpu:{settings.gpus}", "#SBATCH --exclusive"]
    extra += [f"#SBATCH {opt}" for opt in settings.extra_sbatch]
    values = {
        "JOB_NAME": job.name,
        "CPUS": str(settings.cpus),
        "PARTITION": str(partition),
        "ACCOUNT": settings.account,
        "TIME": settings.time_limit,
        "LOG": str(log_dir / f"{job.name}-%j.out"),
        "EXTRA_SBATCH": "\n".join(extra),
        "PHASE": job.phase,
        "RUN": run_command(job, settings),
    }
    text = TEMPLATE.read_text()
    for key, value in values.items():
        text = text.replace(f"@@{key}@@", value)
    if "@@" in text:
        raise ValueError(f"unfilled placeholder in {TEMPLATE.name}")
    return text


def default_runner(argv: Sequence[str], stdin: str | None) -> subprocess.CompletedProcess[str]:
    """Run a command; a call that hangs (a stalled ssh session, say) is cut off after 10 minutes and reported as rc 124."""
    try:
        return subprocess.run(list(argv), input=stdin, capture_output=True, text=True, check=False, timeout=600)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(list(argv), 124, "", "timed out after 600 s")


class SubmitRefused(RuntimeError):
    """Slurm (or the node cap) clearly did not take the job. Any other failure of a submission is uncertain: the job
    may have been accepted although no id came back (a lost reply), so the output root must not be reused."""


class Scheduler:
    """Submits jobs and waits for them. ``runner`` is injectable so tests never touch a cluster."""

    def __init__(
        self, settings: SlurmSettings, runner: Runner = default_runner, sleep: Callable[[float], None] = time.sleep
    ):
        self.settings = settings
        self.runner = runner
        self.sleep = sleep

    def _run(self, script: str) -> subprocess.CompletedProcess[str]:
        """Run a bash snippet locally or on the login host (``bash -s`` over stdin: the login shell may be csh)."""
        if self.settings.ssh_host:
            return self.runner(["ssh", "-o", "BatchMode=yes", self.settings.ssh_host, "bash", "-s"], script)
        return self.runner(["bash", "-s"], script)

    def submit(self, job: JobSpec, script_path: Path) -> str:
        """``sbatch --parsable`` the script; returns the job id. The node-cap command (if any) must admit it first."""
        if self.settings.node_cap_command:
            cap = self._run(f"{self.settings.node_cap_command}\n")
            if cap.returncode != 0:
                raise SubmitRefused(f"node cap refused {job.name}: {(cap.stdout + cap.stderr).strip()[-300:]}")
        dep = f"--dependency=afterok:{':'.join(job.after)} --kill-on-invalid-dep=yes " if job.after else ""
        result = self._run(f"sbatch --parsable {dep}{shlex.quote(str(script_path))}\n")
        words = result.stdout.strip().split(";")[0].split()
        if result.returncode != 0 or not words or not words[0].isdigit():
            message = f"sbatch failed for {job.name}: {(result.stdout + result.stderr).strip()[-300:]}"
            # Slurm clearly refused the job only when sbatch itself exited with an error AND its message is a known
            # rejection with no sign of a lost connection. A timeout, a dropped ssh session, a process ended by a
            # signal (-15 / 143), a controller timeout reported by sbatch (it exits 1 for those too), a reply with
            # no job id, no message or an unknown message leaves it unknown whether Slurm accepted the job.
            text = (result.stdout + result.stderr).strip()
            if (
                0 < result.returncode < SIGNAL_EXIT_FLOOR
                and result.returncode not in UNCERTAIN_EXIT_CODES
                and KNOWN_REJECTIONS.search(text)
                and not LOST_CONNECTION.search(text)
            ):
                raise SubmitRefused(message)
            raise RuntimeError(message)
        return words[0]

    def cancel(self, job_ids: Sequence[str]) -> None:
        """``scancel`` exactly these job ids (the ones this tool submitted); a failure is reported, never raised."""
        if not job_ids:
            return
        result = self._run(f"scancel {' '.join(shlex.quote(j) for j in job_ids)}\n")
        if result.returncode != 0:
            print(f"scancel of {', '.join(job_ids)} failed: {result.stderr.strip()[-200:]}", file=sys.stderr)

    def states(self, job_ids: Sequence[str]) -> dict[str, str]:
        """sacct state of each id. Ids reach a shell on the login host, so anything but digits is a ValueError."""
        for job_id in job_ids:
            if not isinstance(job_id, str) or not re.fullmatch(r"[0-9]+", job_id):
                raise ValueError(f"{job_id!r} is not a Slurm job id")
        result = self._run(f"sacct -X -n -P -j {','.join(shlex.quote(j) for j in job_ids)} -o JobID,State\n")
        if result.returncode != 0:
            raise RuntimeError(f"sacct failed (rc {result.returncode}): {result.stderr.strip()[-200:]}")
        out: dict[str, str] = {}
        for line in result.stdout.splitlines():
            job_id, _, state = line.partition("|")
            if job_id.strip().isdigit():
                out[job_id.strip()] = state.split()[0] if state.strip() else "UNKNOWN"
        return out

    def wait(
        self, job_ids: Sequence[str], poll_seconds: float = 30.0, timeout_seconds: float = 8 * 3600
    ) -> dict[str, str]:
        """Poll until every job is terminal; returns {id: state}. A job whose dependency failed is cancelled (``--kill-on-invalid-dep``)."""
        deadline = time.monotonic() + timeout_seconds
        failures = 0
        while True:
            try:
                states = self.states(job_ids)
                failures = 0
            except RuntimeError:
                failures += 1  # a login-node or accounting hiccup is retried; a persistent one is an error
                if failures >= 5:
                    raise
                self.sleep(poll_seconds)
                continue
            if len(states) == len(job_ids) and all(s in TERMINAL_STATES for s in states.values()):
                return states
            if time.monotonic() > deadline:
                raise TimeoutError(f"jobs not finished after {timeout_seconds:.0f} s: {states}")
            self.sleep(poll_seconds)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Check a Linux runner and optionally hold its shared cell lock through exec.

Both repositories use this wrapper. Keep the lock outside the checkout and
distinct from the launcher's own workspace lock. Configure lease expiry and
fixed ports only on hosts where they apply. No containers or files are removed.
"""

import argparse
import fcntl
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SKILL_GROUPS = ("inference", "optimizations")


class Busy(RuntimeError):
    """Temporary contention. Wait on this job instead of draining the queue."""


def setting(name, default):
    value = int(os.getenv("COSMOS_SKILL_EVAL_" + name, str(default)))
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def eval_config_path(root, skills_dir, skill):
    if skill == "cosmos3-ci-smoke":
        return root / ".github/scripts/skill_eval" / skill / "eval/eval.config"
    direct = root / skills_dir / skill
    if skills_dir != ".agents/skills":
        return direct / "eval/eval.config"
    if skill in SKILL_GROUPS:
        raise ValueError(f"{skills_dir}/{skill} is a reserved skill group directory")
    if skill == "eval":
        for group in SKILL_GROUPS:
            reserved = root / skills_dir / group / "eval"
            if reserved.exists() or reserved.is_symlink():
                raise ValueError(f"{skills_dir}/{group}/eval is a reserved skill group path")
        return direct / "eval/eval.config"
    matches = [
        p
        for p in (direct, *(root / skills_dir / g / skill for g in SKILL_GROUPS))
        if (p / "SKILL.md").is_file() or (p / "eval/eval.config").is_file()
    ]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous skill {skill}: {', '.join(str(p.relative_to(root)) for p in matches)}")
    return (matches[0] if matches else direct) / "eval/eval.config"


def requested_gpus(checkout, skills_dir, skill, case):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", skill):
        raise ValueError("Invalid skill name")
    path = eval_config_path(checkout.resolve(), skills_dir, skill)
    skill_md = path.parents[1] / "SKILL.md"
    if (
        path.resolve() != path
        or not path.is_file()
        or path.stat().st_size > 4 * 1024**2
        or skill_md.resolve() != skill_md
        or not skill_md.is_file()
    ):
        raise ValueError("Expected a regular SKILL.md and eval.config inside the checkout")
    config = json.loads(path.read_text(encoding="utf-8"))
    allowed = {"GITHUB_TOKEN", "HF_TOKEN"}
    if skills_dir == "skills":
        allowed.add("NGC_API_KEY")
    for scope in (config, *config["evals"]):
        names = scope.get("credentials", [])
        if not isinstance(names, list) or any(name not in allowed for name in names):
            raise ValueError("Unapproved credential request in eval.config")
    cases = [entry for entry in config["evals"] if entry["id"] == case]
    if len(cases) != 1:
        raise ValueError("Expected exactly one matching case")
    # Same precedence as the evaluator's task_builder.effective_gpus, including zero.
    count = cases[0].get("gpus")
    if count is None:
        count = config.get("gpus", 0)
    if type(count) is not int or count < 0:
        raise ValueError("Invalid GPU count")
    return count


def probe(*command):
    # The wrapper also launches the evaluator. Its credentials are unnecessary here.
    keys = ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "XDG_RUNTIME_DIR", "LD_LIBRARY_PATH")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=15, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Busy(f"{command[0]} capacity probe failed") from exc
    if result.returncode:
        # Preserve run_matrix's configured one-shot socket repair and subsequent docker info check.
        if command[0] == "docker" and "docker.sock" in result.stderr and "permission denied" in result.stderr.lower():
            print("Controller probe unavailable, deferring socket permissions to the Docker health gate", flush=True)
            return ""
        raise Busy(f"{command[0]} capacity probe failed")
    return result.stdout.strip()


def check_capacity(checkout, count):
    lease = os.getenv("COSMOS_SKILL_EVAL_LEASE_END")
    if lease:
        end = datetime.fromisoformat(lease.replace("Z", "+00:00"))
        if end.tzinfo is None or (end - datetime.now(timezone.utc)).total_seconds() < 3 * 3600:
            raise ValueError("Require an explicit timezone and at least three hours of runner lease")
    minimum = setting("MIN_FREE_GIB", 10)
    app = Path(os.getenv("COSMOS_EVAL_APP_HOST", "/app"))
    disk = app if app.is_absolute() and (app / ".cosmos-skill-eval-task-root").is_file() else checkout
    if shutil.disk_usage(disk).free < minimum * 1024**3:
        raise Busy(f"Less than {minimum} GiB free on task filesystem")
    for port in filter(None, os.getenv("COSMOS_SKILL_EVAL_REQUIRED_PORTS", "").split(",")):
        if not 1 <= int(port) <= 65535:
            raise ValueError("Invalid required TCP port")
        with socket.socket() as sock:
            try:
                sock.bind(("0.0.0.0", int(port)))
            except OSError as exc:
                raise Busy(f"Required TCP port {port} unavailable") from exc
    image = os.getenv("COSMOS_SKILL_EVAL_IMAGE")
    if image:

        def image_name(ref):
            return ref.rsplit("/", 1)[-1].split("@")[0].split(":")[0]

        running = probe("docker", "ps", "--format", "{{.Image}}")
        if any(image_name(ref) == image_name(image) for ref in running.splitlines()):
            raise Busy("Another evaluator controller is running")
    if count:
        rows = probe("nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits")
        # Docker receives a count, not an explicit list of free devices. Never
        # assume a busy GPU will be skipped when allocating the task container.
        limit = setting("MAX_USED_MIB", 512)
        devices = set()
        for row in rows.splitlines():
            index, used, utilization = map(int, row.split(","))
            if used > limit or utilization > 0:
                raise Busy(f"GPU {index} busy ({used} MiB used, {utilization}% utilization)")
            devices.add(index)
        if len(devices) < count:
            raise Busy(f"Need {count} GPUs, found {len(devices)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--skills-dir", choices=[".agents/skills", "skills"], default=".agents/skills")
    parser.add_argument("--skill", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    count = requested_gpus(args.checkout, args.skills_dir, args.skill, args.case)
    lock = Path(
        os.getenv("COSMOS_SKILL_EVAL_LOCK_FILE", Path.home() / f".cosmos-skill-eval-{socket.gethostname()}.lock")
    )
    if not lock.is_absolute():
        raise ValueError("Runner lock path must be absolute")
    deadline = time.monotonic() + setting("WAIT_SECONDS", 300 if command else 0)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                check_capacity(args.checkout, count)
                break
            except (BlockingIOError, Busy) as exc:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise Busy(f"Runner unavailable: {exc}") from exc
                print(f"Waiting for runner capacity: {exc}", flush=True)
                time.sleep(min(30, left))
        print(f"Runner preflight passed ({count} GPUs requested)", flush=True)
        if command:
            os.set_inheritable(fd, True)
            os.execvp(command[0], command)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (Busy, OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Runner preflight failed: {exc}")

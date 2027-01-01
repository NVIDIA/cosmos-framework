# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-turn Harbor examples for a policy restricted to two file operations."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import stat
import subprocess
import sys
from pathlib import Path

from harbor.environments.base import ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.utils.scripts import build_execution_command
from harbor.verifier.verifier import Verifier

_TASKS = Path(__file__).resolve().parent / "tasks"
_OPTIONS = ("A", "B")
_VERIFIER_SHA256 = "337f8a40d14c4e4a4553c33c83ce7b3d7b7abec8de97e34cd9a55738d321720d"


def _read(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 8192:
            raise ValueError("invalid task file")
        return stream.read(8193)


def _fresh(path: Path) -> None:
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("use a canonical absolute directory")
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    if path.stat().st_uid != os.getuid() or any(path.iterdir()):
        raise ValueError("use your own empty directory for each trial")


def _write(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)


def _instance(split: str, root: Path, seed: int | None) -> Task:
    """Keep the original tasks immutable. Generate a private, reproducible input before any action."""
    source = _TASKS / split
    # The task title describes the fixture. Only the body is the model's prompt.
    title, _, instruction = _read(source / "instruction.md").decode().partition("\n\n")
    if not title.startswith("# ") or not instruction.strip():
        raise ValueError("expected a task heading and instruction body")
    data = _read(source / "environment/records.json")
    if data != _read(source / "tests/expected.json"):
        raise ValueError("task inputs disagree")
    if seed is not None:
        rng = random.Random(f"{split}/{seed}")
        target = rng.choice(_OPTIONS)
        rows = {key: rng.choice(_OPTIONS) for key in _OPTIONS}
        prefix = "locker key is " if split == "train" else "lens "
        old = prefix + json.loads(data)["target"] + "."
        if instruction.count(old) != 1:
            raise ValueError("missing task target")
        instruction = instruction.replace(old, prefix + target + ".")
        data = (json.dumps({"target": target, "rows": rows}) + "\n").encode()
    root.mkdir(mode=0o700)
    for folder in ("environment", "tests"):
        (root / folder).mkdir(mode=0o700)
    for name in ("task.toml", "environment/Dockerfile", "tests/test.sh"):
        _write(root / name, _read(source / name))
    _write(root / "instruction.md", instruction.encode())
    _write(root / "environment/records.json", data)
    _write(root / "tests/expected.json", data)
    return Task(root)


class _VerifierTransport:
    """Translate the stock Linux verifier's fixed requests without evaluating any shell string."""

    def __init__(self, task: Task, paths: TrialPaths, workspace: Path, original: bytes):
        self.os = task.config.environment.os
        self.paths = paths
        self.workspace = workspace
        self.expected = original
        self.script = task.paths.tests_dir / "test.sh"
        self.capabilities = EnvironmentCapabilities(mounted=True)
        self.phase = "upload"

    def _check(self, directory: Path) -> None:
        if directory.resolve() != directory or _read(directory / "expected.json") != self.expected:
            raise ValueError("verifier reference changed")
        if hashlib.sha256(_read(directory / "test.sh")).hexdigest() != _VERIFIER_SHA256:
            raise ValueError("unrecognized verifier")

    async def upload_dir(self, source_dir, target_dir) -> None:
        if self.phase != "upload" or target_dir != "/tests":
            raise ValueError("unexpected upload")
        if any(self.paths.verifier_dir.iterdir()):
            raise ValueError("refuse stale grading output")
        self._check(Path(source_dir))
        self.phase = "prepare"

    async def exec(self, command, *, user=None, env=None) -> ExecResult:
        output = self.paths.test_stdout_path
        stdout = "/logs/verifier/" + output.name
        run = build_execution_command("/tests/test.sh", stdout, task_os=self.os)
        if env is not None:
            raise ValueError("unexpected verifier environment")
        if self.phase == "prepare" and command == "chmod +x /tests/test.sh" and user == "root":
            # The adapter runs the Python source with an interpreter. No mode or user change is needed.
            self._check(self.script.parent)
            self.phase = "run"
        elif self.phase == "run" and command == run and user is None:
            self._check(self.script.parent)
            with output.open("xb") as log:
                subprocess.run(
                    [sys.executable, "-IB", str(self.script)],
                    cwd=self.workspace,
                    env={"HARBOR_GRADE_DIR": str(self.paths.verifier_dir)},
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=10,
                    check=True,
                )
            self.phase = "done"
        else:
            raise ValueError("unsupported verifier request")
        return ExecResult(return_code=0)


class HarborSession:
    """One decision pair, one private workspace and one grading attempt."""

    def __init__(self, split: str, workspace: Path, logs: Path, seed: int | None = None):
        if split not in ("train", "eval") or (seed is not None and (type(seed) is not int or seed < 0)):
            raise ValueError("expected train or eval, and an optional nonnegative integer seed")
        workspace, logs = Path(workspace), Path(logs)
        if workspace.is_relative_to(logs) or logs.is_relative_to(workspace):
            raise ValueError("separate the workspace and logs")
        for path in (workspace, logs):
            _fresh(path)
        self.split = split
        self.workspace = workspace
        self.paths = TrialPaths(trial_dir=logs)
        self.paths.verifier_dir.mkdir(mode=0o700)
        self.task = _instance(split, logs / "input", seed)
        self.instruction = self.task.instruction.strip()
        self._original = _read(logs / "input/environment/records.json")
        _write(workspace / "records.json", self._original)
        self._identities = {
            p: p.stat() for p in (workspace, logs, logs / "input", logs / "input/tests", self.paths.verifier_dir)
        }
        self._turn = 0
        self._graded = False

    def _check_dirs(self) -> None:
        for path, original in self._identities.items():
            if path.resolve() != path or not os.path.samestat(path.stat(), original):
                raise ValueError("trial directory changed")

    @property
    def done(self) -> bool:
        return self._turn == 2

    def choices(self) -> list[str]:
        return [] if self.done else list(_OPTIONS)

    @property
    def tools(self) -> list[dict]:
        if self.done:
            return []
        name, field = ("lookup", "key") if self._turn == 0 else ("submit", "code")
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Look up the requested key." if self._turn == 0 else "Submit the selected code.",
                    "parameters": {
                        "type": "object",
                        "properties": {field: {"type": "string", "enum": self.choices()}},
                        "required": [field],
                        "additionalProperties": False,
                    },
                },
            }
        ]

    def choose(self, value: str) -> str:
        if type(value) is not str or value not in self.choices():
            raise ValueError("choose a single available letter")
        self._check_dirs()
        if self._turn == 0:
            data = _read(self.workspace / "records.json")
            if data != self._original:
                raise ValueError("task file changed")
            code = json.loads(data)["rows"][value]
            _write(self.workspace / "lookup.txt", f"{value}\n".encode())
            if self.split == "train":
                text = f"Locker {value} has bin code {code}. Submit the bin code. Reply with A or B."
            else:
                text = f"Lens {value} requires filter {code}. Select the filter. Reply with A or B."
        else:
            _write(self.workspace / "submit.txt", f"{value}\n".encode())
            text = "Submission recorded."
        self._turn += 1
        return text

    def step(self, name: str, arguments: dict) -> dict:
        tool, field = ("lookup", "key") if self._turn == 0 else ("submit", "code")
        if self.done or name != tool or type(arguments) is not dict or set(arguments) != {field}:
            raise ValueError("unexpected tool or arguments")
        return {"observation": self.choose(arguments[field]), "done": self.done}

    def apply(self, action: str) -> dict:
        verb = "lookup" if self._turn == 0 else "submit"
        if type(action) is not str or action not in (f"{verb} A", f"{verb} B"):
            raise ValueError("unexpected action")
        return self.step(verb, {"key" if self._turn == 0 else "code": action[-1]})

    async def verify(self) -> float:
        if not self.done or self._graded:
            raise ValueError("grade a completed trial exactly once")
        self._graded = True
        self._check_dirs()
        transport = _VerifierTransport(self.task, self.paths, self.workspace, self._original)
        result = await Verifier(task=self.task, trial_paths=self.paths, environment=transport).verify()
        score = result.rewards["reward"]
        if transport.phase != "done" or score not in (0.0, 1.0):
            raise ValueError("incomplete or nonbinary grade")
        return float(score)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Harbor control. This produces no training records.")
    parser.add_argument("--split", choices=("train", "eval"), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    session = HarborSession(**vars(parser.parse_args()))
    print(session.instruction)
    while not session.done:
        print(session.apply(input())["observation"])
    print(json.dumps({"controlled": True, "reward": asyncio.run(session.verify())}))


if __name__ == "__main__":
    main()

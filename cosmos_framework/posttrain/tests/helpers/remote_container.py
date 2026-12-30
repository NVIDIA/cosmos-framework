# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A task container on the local disk whose filesystem is apart from the trial, as a remote sandbox.

Harbor sees ``mounted=False``: every container path, ``/logs`` included, lives under ``root``, so the
controller reads the agent's and verifier's logs only after Harbor downloads them, and
``stop(delete=True)`` removes the whole root, as a deleted sandbox. Commands run in bash with the
container paths in the command, working directory and environment values rewritten under ``root``
(never inside files: a task script names its paths under ``$CONTAINER_ROOT``, which ``defaults`` can
set); ``defaults`` are the exec environment every command starts from. Each start copies ``image``, a local
directory standing in for the image's filesystem, and seeds the workdir with the task's
``environment/`` files, as a prebuilt image would hold them.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
from pathlib import Path

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities

PREFIXES = (
    "/logs",
    "/harbor-runtime",
    "/var/tmp",
    "/opt/dsh",
    "/usr/bin/python3",
    "/app",
    "/tests",
    "/installed-agent",
)


class RemoteContainer(BaseEnvironment):
    def __init__(self, *args, root: str, image: str, defaults: dict[str, str] | None = None, **kwargs) -> None:
        self.root, self.image = Path(root), Path(image)
        self.defaults = dict(defaults or {})
        super().__init__(*args, **kwargs)

    @staticmethod
    def type() -> str:
        return "posttrain-test-remote-container"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(mounted=False)

    def _validate_definition(self) -> None:
        pass

    def path(self, container_path: str) -> Path:
        return self.root / container_path.lstrip("/")

    def _local(self, text: str) -> str:
        prefixes = "|".join(re.escape(prefix) for prefix in PREFIXES)
        return re.sub(rf"(?<![\w.])({prefixes})(?![\w-])", lambda match: str(self.path(match.group(1))), text)

    async def start(self, force_build: bool) -> None:
        await asyncio.to_thread(shutil.copytree, self.image, self.root, symlinks=True)
        workdir = self.path(self.task_env_config.workdir)
        await asyncio.to_thread(shutil.copytree, self.environment_dir, workdir, symlinks=True)
        for name in ("agent", "verifier", "artifacts"):
            self.path(f"/logs/{name}").mkdir(parents=True, exist_ok=True)

    async def stop(self, delete: bool) -> None:
        if delete and self.root.exists():
            await asyncio.to_thread(shutil.rmtree, self.root)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        local_env = {key: self._local(value) for key, value in (self._merge_env(env) or {}).items()}
        workdir = self.path(cwd or self.task_env_config.workdir or "/")
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            self._local(command),
            cwd=workdir if workdir.is_dir() else self.root,
            env={**self.defaults, **local_env},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            # A cancelled exec ends its process group, as the remote sandboxes' own execs do.
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            raise
        return ExecResult(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        target = self.path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copyfile, source_path, target)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await asyncio.to_thread(shutil.copytree, source_dir, self.path(target_dir), dirs_exist_ok=True, symlinks=True)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copyfile, self.path(source_path), target)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        await asyncio.to_thread(shutil.copytree, self.path(source_dir), target_dir, dirs_exist_ok=True, symlinks=True)

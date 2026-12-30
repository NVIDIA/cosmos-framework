# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Install the locked official ARM64 or AMD64 CLI distributions during image construction."""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

CODEX_VERSION = "0.155.1"
CLAUDE_VERSION = "2.1.280"
ARCHIVES: dict[str, dict[str, tuple[str, str]]] = {
    "aarch64": {
        "codex": (
            f"https://registry.npmjs.org/@openai/codex/-/codex-{CODEX_VERSION}-linux-arm64.tgz",
            "X3fRXm2orhJ3KeB8LgKym4XDUiQaqaOGuaa181bcHTsQI7C8m6tcQQbQsKDzT/2IibikzgYL82jvsgMbq43jww==",
        ),
        "claude": (
            f"https://registry.npmjs.org/@anthropic-ai/claude-code-linux-arm64/-/claude-code-linux-arm64-{CLAUDE_VERSION}.tgz",
            "zB4oqrFwimkV/FmBOkVxvv8iYgsuDSp7/MY8uYTns4SCE4DwdHz58X1cO1sgqLnCR96A0oU7Yirov1Uk3iGKAA==",
        ),
    },
    "x86_64": {
        "codex": (
            f"https://registry.npmjs.org/@openai/codex/-/codex-{CODEX_VERSION}-linux-x64.tgz",
            "atv3HF0mubqB0J/XkQ2JopqKzXJ+/7aQtTB2MkJ9MrraujMIz8zbCCLylLkN3PzpVGTJzzQFN/wD1oq8oJPJKg==",
        ),
        "claude": (
            f"https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-{CLAUDE_VERSION}.tgz",
            "dJHWFrDSIZ26hdLucnK3ehLmzdzYl3MsPC1RzUctAUaYnZlH5kfAZxnK8qYRAQ89GX3OPrLsnFdt/QnP+0Ck6Q==",
        ),
    },
}
ELF_MACHINE = {"aarch64": 183, "x86_64": 62}


def validate_binary(binary: Path, machine: str) -> None:
    with binary.open("rb") as source:
        header = source.read(20)
    if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != ELF_MACHINE[machine]:
        raise ValueError(f"Expected a {machine} native ELF executable: {binary}")


def main() -> None:
    machine = os.uname().machine
    if machine not in ARCHIVES:
        raise RuntimeError(f"Unsupported CLI architecture: {machine}")
    cache = Path(os.environ["AGENT_BUILD_CACHE"])
    cache.mkdir(parents=True, exist_ok=True)
    root = Path("/opt/agent-tools")
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ARCHIVES[machine].items():
        archive = cache / url.rsplit("/", 1)[-1]
        if not archive.exists():
            with urlopen(url, timeout=60) as source, archive.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        with archive.open("rb") as source:
            actual = base64.b64encode(hashlib.file_digest(source, "sha512").digest()).decode()
        if actual != expected:
            raise ValueError(f"Integrity mismatch for {archive}; preserve it for diagnosis")
        destination = root / name
        destination.mkdir(exist_ok=True)
        with tarfile.open(archive) as source:
            source.extractall(destination, filter="data")
        executables = []
        for filename in (name, name + ".exe"):
            executables.extend(p for p in destination.rglob(filename) if p.is_file())
        if len(executables) != 1:
            raise ValueError(f"Expected one {name} executable, found {executables}")
        binary = executables[0]
        validate_binary(binary, machine)
        binary.chmod(0o755)
        link = Path("/usr/local/bin") / name
        if not link.exists():
            link.symlink_to(binary)
        elif link.resolve() != binary.resolve():
            raise ValueError(f"Refusing to replace pre-existing CLI: {link}")
        print(f"Installed {name}: {binary}", flush=True)


if __name__ == "__main__":
    main()

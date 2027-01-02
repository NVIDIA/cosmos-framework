# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Apply the physical-core cache to the container's TransferQueue before Ray starts."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ORIGINAL_SHA256 = "988767d639eb7f618d88b4b84b5a1a6473b677e5564b8d7274dd33287ed52056"
PATCHED_SHA256 = "e6c3aef616b48dc4c7e364ead165ed9966e0bb61cf2c6585de3d13b7655e79ad"


def apply_patch(target: Path) -> None:
    """Publish only a verified result. A mounted package can be shared by other jobs."""
    if not target.is_file():
        print(f"Skipping TransferQueue patch because {target} was not found", file=sys.stderr)
        return
    target = target.resolve(strict=True)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest == PATCHED_SHA256:
        print(f"TransferQueue physical-core cache already installed in {target}")
        return
    if digest != ORIGINAL_SHA256:
        print(f"Skipping TransferQueue patch for unrecognized {target} ({digest})", file=sys.stderr)
        return
    if not shutil.which("findmnt") or not shutil.which("patch"):
        print("Skipping TransferQueue patch because findmnt or patch is unavailable", file=sys.stderr)
        return
    mount = subprocess.run(["findmnt", "-n", "-o", "TARGET", "-T", str(target)], capture_output=True, text=True)
    if mount.returncode or mount.stdout.strip() != "/":
        print(f"Skipping TransferQueue patch outside the container root filesystem: {target}", file=sys.stderr)
        return

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        shutil.copy(target, staged)
        subprocess.run(
            ["patch", "-t", "-N", "-F", "0", "-i", str(Path(__file__).with_suffix(".diff")), staged.name],
            cwd=tmp,
            check=True,
        )
        if hashlib.sha256(staged.read_bytes()).hexdigest() != PATCHED_SHA256:
            raise RuntimeError(f"Unexpected patched TransferQueue digest for {target}")
        staged.replace(target)
    print(f"Enabled TransferQueue physical-core cache in {target}")


def main() -> None:
    # Looking up a submodule would import transfer_queue and its runtime dependencies.
    spec = importlib.util.find_spec("transfer_queue")
    if spec is None or spec.origin is None:
        print("Skipping TransferQueue patch because the package was not found", file=sys.stderr)
        return
    apply_patch(Path(spec.origin).parent / "utils" / "common.py")


if __name__ == "__main__":
    main()

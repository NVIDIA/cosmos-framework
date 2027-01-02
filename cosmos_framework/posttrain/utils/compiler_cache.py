# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Per-node compiler workspace for Slurm Ray containers, before importing CUDA libraries."""

from __future__ import annotations

import argparse
import mmap
import os
import re
import secrets
import shlex
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

_PARENT = Path("/var/tmp")


def _workspace() -> Path:
    job = os.environ["SLURM_JOB_ID"]
    if not re.fullmatch(r"[0-9]+", job):
        raise ValueError("Invalid SLURM_JOB_ID")
    return _PARENT.resolve(strict=True) / f"posttrain-{job}"


def _filesystem(path: Path) -> str:
    """Identify the backing filesystem of the actual container mount, including bind mounts."""
    device = path.stat().st_dev
    pair = f"{os.major(device)}:{os.minor(device)}"
    with Path("/proc/self/mountinfo").open() as mounts:
        for line in mounts:
            if line.split(maxsplit=3)[2] == pair:
                return line.split(" - ", 1)[1].split()[0]
    raise OSError(f"Cannot identify the mount for {path}")


def cache_paths(root: Path) -> dict[str, str]:
    """Compiler outputs only. The launcher, Ray and Harbor own the rest of the runtime."""
    return {
        "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
        "TRITON_CACHE_DIR": str(root / "triton"),
        "TRITON_HOME": str(root / "triton-home"),
        "CUDA_CACHE_PATH": str(root / "cuda"),
        "PYTORCH_KERNEL_CACHE_PATH": str(root / "torch-kernels"),
        "TORCH_EXTENSIONS_DIR": str(root / "extensions"),
        "NUMBA_CACHE_DIR": str(root / "numba"),
        "VLLM_CACHE_ROOT": str(root / "vllm"),
        "FLASHINFER_WORKSPACE_BASE": str(root / "flashinfer"),
    }


def enter() -> dict[str, str]:
    """Reserve a new job directory exclusively and verify it can host compiled code."""
    started = time.perf_counter()
    root = _workspace()
    fs = _filesystem(root.parent)
    allowed = ("ext4", "xfs", "btrfs")
    if fs not in allowed:
        raise OSError(f"Expected {allowed} at {root.parent}, found {fs}")
    capacity = os.statvfs(root.parent)
    free = capacity.f_frsize * capacity.f_bavail
    inodes = capacity.f_favail
    if free < 1 << 30 or inodes < 4096:
        raise OSError(f"Insufficient compiler cache space at {root.parent} ({free} bytes, {inodes} inodes)")
    token = secrets.token_hex(16)
    root.mkdir(mode=0o700)
    paths = cache_paths(root / "driver")
    try:
        for path in paths.values():
            Path(path).mkdir(parents=True, mode=0o700)
        # CUDA extensions must be executable mappings even where the mount is writable.
        with tempfile.TemporaryFile(dir=root) as probe:
            probe.write(bytes(mmap.PAGESIZE))
            probe.flush()
            with mmap.mmap(probe.fileno(), mmap.PAGESIZE, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_EXEC):
                pass
        (root / ".owner").write_text(token)
    except BaseException:
        shutil.rmtree(root)
        raise
    elapsed = time.perf_counter() - started
    print(
        f"[cache] host={socket.gethostname()} root={root} fs={fs} free_bytes={free} free_inodes={inodes} "
        f"write=ok exec_map=ok init_s={elapsed:.6f}",
        file=sys.stderr,
    )
    return {
        **paths,
        "POSTTRAIN_NODE_CACHE_ROOT": str(root),
        "POSTTRAIN_CACHE_OWNER": token,
        "POSTTRAIN_CACHE_NODE_S": str(elapsed),
        "POSTTRAIN_CACHE_FS": fs,
    }


def leave() -> None:
    """Never clean a caller's parent directory, a stale allocation or another launch."""
    root = _workspace()
    marker = root / ".owner"
    if (
        str(root) != os.environ["POSTTRAIN_NODE_CACHE_ROOT"]
        or root.is_symlink()
        or marker.is_symlink()
        or marker.read_text() != os.environ["POSTTRAIN_CACHE_OWNER"]
    ):
        raise RuntimeError(f"Refusing to clean unowned cache at {root}")
    shutil.rmtree(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enter", "leave"))
    if parser.parse_args().action == "leave":
        leave()
        return
    for name, value in enter().items():
        print(f"export {name}={shlex.quote(value)}")


if __name__ == "__main__":
    main()

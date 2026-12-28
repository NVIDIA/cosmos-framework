# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Score into a fresh directory next to ``--out-root`` and swap it in only once the run has succeeded.

Nothing under ``--out-root`` is deleted or rewritten while a run is going: every job writes into
``<parent>/.<name>.run-<run id>`` (the same filesystem, so the swap is a rename, and the cluster nodes see it). The last
step of a run (the headline job on the cluster, the end of ``run`` locally) checks the summary and calls
:func:`publish`: the old ``--out-root`` becomes ``previous_results`` inside the new one (an older ``previous_results``
is dropped only after the swap worked) and the new directory takes its place. A run that fails, times out or writes an
invalid summary leaves ``--out-root`` as it was, and its directory stays for debugging.

This module imports nothing but the standard library: the submitting host has no numerical stack.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import secrets
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

SENTINEL = ".cluster_score_run"  # in a directory this tool made; holds the run id of the run that wrote it
ARCHIVE = "previous_results"  # inside the published directory: what it replaced


def new_run_id() -> str:
    """Sortable by start time (to the nanosecond), so a run that is older than the published one can be told apart.

    Built from one reading of the clock, in UTC: ids made on hosts in different time zones, or across a daylight-saving
    change, still sort by when the runs really started.
    """
    now_ns = time.time_ns()
    seconds, nanos = divmod(now_ns, 10**9)
    return f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime(seconds))}{nanos:09d}-{secrets.token_hex(3)}"


def run_dir_for(out_root: Path, run_id: str) -> Path:
    return out_root.with_name(f".{out_root.name}.run-{run_id}")


def ledger_for(out_root: Path, run_id: str) -> Path:
    """Where the submitting command records the Slurm job ids of a run: next to the run directory, not inside it, because
    the headline job can publish (move) the run directory before the submitter has finished writing."""
    return out_root.with_name(f".{out_root.name}.submitted-{run_id}.json")


def create_run_dir(out_root: Path, run_id: str) -> Path:
    run_dir = run_dir_for(out_root, run_id)
    out_root.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    (run_dir / SENTINEL).write_text(run_id)
    return run_dir


def check_out_root(out_root: Path) -> None:
    """Refuse an ``--out-root`` that a swap would move away although this tool did not make it."""
    if out_root.parent == out_root:
        raise SystemExit("--out-root may not be the filesystem root")
    if not os.path.lexists(out_root):
        return
    if out_root.is_symlink() or not out_root.is_dir():
        raise SystemExit(f"--out-root {out_root} exists and is not a directory")
    marker = out_root / SENTINEL
    if (marker.is_symlink() or not marker.is_file()) and any(out_root.iterdir()):
        raise SystemExit(
            f"--out-root {out_root} already holds files that this tool did not create (no {SENTINEL} file); the new "
            f"results would replace it. Use an empty or new --out-root"
        )


def _published_run_id(out_root: Path) -> str:
    try:
        return (out_root / SENTINEL).read_text().strip()
    except OSError:
        return ""


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path, ignore_errors=True)


@contextlib.contextmanager
def _one_publisher_at_a_time(out_root: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``<parent>/.<name>.publish.lock`` so the freshness check and the swap of two runs
    that finish together cannot interleave. When the lock cannot be taken (a filesystem without ``flock``, ``ENOLCK``)
    nothing is published: without it a slow older publisher could replace a newer one."""
    lock = out_root.with_name(f".{out_root.name}.publish.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as e:
            raise SystemExit(
                f"cannot lock {lock} ({e}); not publishing, because two runs could swap at the same time. The run's "
                f"files stay in its own directory; rename the run directory into place yourself, or use a filesystem with flock"
            ) from e
        yield
    finally:
        os.close(fd)


def publish(run_dir: Path, out_root: Path) -> bool:
    """Make ``run_dir`` the new ``out_root``, keeping the directory it replaces as ``out_root/previous_results``.

    The caller has already validated the results. Two renames, the second undone if it fails. Between them ``out_root``
    does not exist for an instant, and a process killed exactly there leaves the old results in
    ``run_dir/previous_results`` (``out_root`` missing): move that folder back, or move ``run_dir`` into place. A run
    that started before the published one is refused: its results would be older than what is there.
    Returns whether an earlier ``out_root`` was kept as ``previous_results``.
    """
    with _one_publisher_at_a_time(out_root):
        check_out_root(out_root)
        run_id = (run_dir / SENTINEL).read_text().strip()
        published = _published_run_id(out_root)
        if published > run_id:
            raise SystemExit(
                f"{out_root} already holds the results of a newer run ({published}); this run ({run_id}) is not "
                f"published. Its files stay in {run_dir}"
            )
        kept = os.path.lexists(out_root) and any(out_root.iterdir())
        if kept:
            os.rename(out_root, run_dir / ARCHIVE)
        elif os.path.lexists(out_root):
            out_root.rmdir()  # an empty directory holds nothing to keep
        try:
            os.rename(run_dir, out_root)
        except BaseException:
            if kept:
                os.rename(run_dir / ARCHIVE, out_root)
            raise
        if kept:
            _remove(out_root / ARCHIVE / ARCHIVE)  # the copy from two runs ago, dropped only now that the swap worked
        return kept

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The scoring phases of one unit and of one sensor group: decode (optional) -> counts -> headline.

These call the framework's own radar KPI code: :mod:`dit_headline_counts` writes the per-clip Strict F1 / ceiling_v2
count files of a dump directory, :mod:`dit_headline_kpi` turns the count files into the headline (Strict F1 ÷ ceiling
v2, no-history split, drive-bootstrap CIs, paired comparison, display floor, calibrated cut-off rule). Nothing here
computes a KPI; it only runs those steps in order, on any backend, and records how long each took.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cosmos_framework.tools.tokenizer.radar import dit_headline_counts, dit_headline_kpi
from cosmos_framework.tools.tokenizer.radar.cluster_score.spec import (
    Plan,
    Unit,
    decode_argv,
    decoded_dir,
)


def counts_dir(out_root: Path, unit: Unit) -> Path:
    return out_root / "counts" / unit.name


def status_path(out_root: Path, unit: Unit, phase: str) -> Path:
    return out_root / "status" / f"{unit.name}.{phase}.json"


def source_dir(out_root: Path, unit: Unit, decode_command: str | None) -> Path:
    """The directory the counting step reads: the decode's output when the run decodes, else the unit's own dumps."""
    return decoded_dir(out_root, unit) if decode_command else unit.dump_dir


def _shown(out_root: Path, path: Path) -> str:
    """``path`` as recorded in a status file: relative to ``out_root`` when it lies under it. The run is written into a
    temporary directory that is renamed to ``--out-root`` afterwards, so an absolute path under it would not survive."""
    return str(path.relative_to(out_root)) if path.is_relative_to(out_root) else str(path)


def _record(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def run_decode(unit: Unit, out_root: Path, decode_command: str) -> dict[str, Any]:
    """Run the user's calibrated re-decode for the unit; its output directory must hold the dumps and their MANIFEST.json."""
    out_dir = decoded_dir(out_root, unit)
    shutil.rmtree(out_dir, ignore_errors=True)  # a no-op decode must not pass on a previous run's dumps
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    result = subprocess.run(decode_argv(decode_command, unit, out_dir), check=False)
    status: dict[str, Any] = {
        "unit": unit.name,
        "phase": "decode",
        "rc": result.returncode,
        "out_dir": _shown(out_root, out_dir),
    }
    if result.returncode == 0 and not any(out_dir.rglob("*_radar_kpi.npz")):
        status["rc"] = 1
        status["error"] = f"decode wrote no *_radar_kpi.npz under {out_dir}"
    status["seconds"] = round(time.monotonic() - start, 1)
    _record(status_path(out_root, unit, "decode"), status)
    if status["rc"]:
        raise RuntimeError(f"decode of {unit.name} failed: {status.get('error', 'rc ' + str(result.returncode))}")
    return status


def run_counts(
    unit: Unit,
    out_root: Path,
    workers: int,
    decode_command: str | None = None,
    motion_cache: Path | None = None,
    no_write_under: Sequence[Path] = (),
    sensor_velocity_gate: bool | None = None,
) -> dict[str, Any]:
    """Per-clip count files of the unit's dumps (``dit_headline_counts``), into ``counts/<unit>`` (rebuilt each run).

    ``motion_cache`` is ``dit_headline_counts --motion-cache``: one fitted motion per clip, shared by every arm that
    is given the same directory, so the arms are scored against one ceiling whatever their own control rasters are.
    Without it each dump's ceiling uses the motion fitted to its own raster. The status file records which was used.

    ``no_write_under`` (the published ``--out-root``): a cache miss that would write there, through a link inside the
    cache, fails the unit; hits through such a link are still read.

    ``sensor_velocity_gate`` is ``dit_headline_counts --[no-]sensor-velocity-gate``: ``None`` keeps the default
    (``calibration.SENSOR_VELOCITY_GATE``, on, which needs ``motion_cache``); ``False`` is the pre-2026-11-23 ego-speed
    gate, which keeps the cache optional. The status file records the gate used.
    """
    src = source_dir(out_root, unit, decode_command)
    if not src.is_dir():
        raise FileNotFoundError(f"{unit.name}: dump directory {src} does not exist")
    out = counts_dir(out_root, unit)
    shutil.rmtree(out, ignore_errors=True)
    start = time.monotonic()
    argv = [str(src), "--out", str(out), "--workers", str(workers)]
    if motion_cache is not None:
        argv += ["--motion-cache", str(motion_cache)]
    for protected in no_write_under:
        argv += ["--no-write-under", str(protected)]
    if sensor_velocity_gate is not None:
        argv.append("--sensor-velocity-gate" if sensor_velocity_gate else "--no-sensor-velocity-gate")
    rc = dit_headline_counts.main(argv)
    written = sum(1 for _ in out.rglob("*.json")) if out.exists() else 0
    status: dict[str, Any] = {
        "unit": unit.name,
        "phase": "counts",
        "rc": rc,
        "dump_dir": _shown(out_root, src),
        "motion_cache": None if motion_cache is None else str(motion_cache),
        "sensor_velocity_gate": dit_headline_counts.cal.sensor_velocity_gate_on(sensor_velocity_gate),
        "count_files": written,
        "calibrated_cutoff": dit_headline_kpi.cutoff_of(src),
        "seconds": round(time.monotonic() - start, 1),
    }
    _record(status_path(out_root, unit, "counts"), status)
    if rc or written == 0:
        raise RuntimeError(f"{unit.name}: counting wrote {written} count files (rc {rc}) from {src}")
    return status


def headline_path(out_root: Path, group: str) -> Path:
    return out_root / "headline" / ("headline.json" if group == "all" else f"headline-{group}.json")


def run_headline(
    plan: Plan,
    out_root: Path,
    manifest: Path,
    *,
    reps: int = 2000,
    seed: int = 0,
    extra_args: Sequence[str] = (),
) -> list[Path]:
    """One ``dit_headline_kpi`` run per sensor group (``all`` for arms without sensors); returns the JSON files.

    A pair below the display floor or not at a calibrated cut-off is not an error here: the result lists it in its
    appendix, exactly as ``dit_headline_kpi`` does.
    """
    written: list[Path] = []
    for group, (units, pairs) in plan.groups().items():
        out = headline_path(out_root, group)
        out.parent.mkdir(parents=True, exist_ok=True)
        argv = ["--manifest", str(manifest), "--reps", str(reps), "--seed", str(seed), "--out", str(out), *extra_args]
        for unit in units:
            argv += ["--counts", f"{unit.name}={counts_dir(out_root, unit)}"]
        for a, b in pairs:
            argv += ["--pair", f"{a}:{b}"]
        start = time.monotonic()
        rc = dit_headline_kpi.main(argv)
        if rc not in (0, 2) or not out.exists():
            raise RuntimeError(f"headline of group {group} failed (rc {rc})")
        _record(
            out_root / "status" / f"headline-{group}.json",
            {"phase": "headline", "group": group, "rc": rc, "seconds": round(time.monotonic() - start, 1)},
        )
        written.append(out)
    return written

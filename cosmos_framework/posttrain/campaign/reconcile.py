# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Validate published packages and file them by outcome: the step that turns ``READY`` into ``DONE``.

A writer never certifies its own output. ``READY`` means the writer believes it published;
``DONE`` means this pass checked the package against its own manifest and filed it at
``<root>/packages/<task>/<success|failure>/<package_id>/``, the layout downstream converters read.

Nothing is deleted. A package that fails a check moves to ``<root>/_quarantine/`` beside a
``.reason.json``, so a wrong gate can be re-run over what it rejected. Filing is a rename to a
destination derived from the package's identity, so a pass is safe to repeat, to run while
workers are still publishing, and to run beside another pass: a package another pass moved first
is counted as ``moved_elsewhere``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from cosmos_framework.posttrain.embodied.sink import package_files, path_component, sha256_file
from cosmos_framework.posttrain.embodied.sinks.package import FILED

QUARANTINE = "_quarantine"
REQUIRED_FIELDS = ("package_id", "outcome", "success", "length", "cameras", "payload_sha256")
_PER_FRAME = ("action", "state61", "raw_proprio", "reward", "terminated", "truncated")


def _refuse_nonfinite(literal: str) -> float:
    raise ValueError(f"non-finite number {literal}")


def validate_package(pkg_dir: str, *, check_video: bool = True) -> list[str]:
    """Every reason ``pkg_dir`` is not a valid package; empty when it is."""
    try:
        with open(os.path.join(pkg_dir, "episode.json"), "rb") as f:
            meta = json.loads(f.read(), parse_constant=_refuse_nonfinite)
    except (OSError, ValueError) as exc:
        return [f"episode.json unreadable: {exc}"]
    if not isinstance(meta, dict):
        return ["episode.json is not an object"]
    missing = [k for k in REQUIRED_FIELDS if k not in meta]
    if missing:
        return [f"episode.json lacks {missing}"]
    reasons = _check_fields(meta)
    if reasons:
        return reasons
    if meta["package_id"] != os.path.basename(pkg_dir.rstrip("/")):
        reasons.append(f"package_id {meta['package_id']!r} does not name this directory")
    expected = {*package_files(meta["cameras"]), "READY", "DONE"}
    present = set(os.listdir(pkg_dir))
    reasons += [f"missing {name}" for name in sorted(expected - present - {"DONE"})]
    reasons += [f"unexpected {name}" for name in sorted(present - expected)]
    payload = set(package_files(meta["cameras"])[1:])
    if set(meta["payload_sha256"]) != payload:
        reasons.append(f"payload_sha256 covers {sorted(meta['payload_sha256'])}, the payload is {sorted(payload)}")
    for name, digest in sorted(meta["payload_sha256"].items()):
        if name in present and sha256_file(os.path.join(pkg_dir, name)) != digest:
            reasons.append(f"{name}: sha256 does not match episode.json")
    if reasons:
        return reasons
    length = meta["length"]
    reasons += _check_frames(os.path.join(pkg_dir, "frames.npz"), length)
    if check_video:
        for camera in meta["cameras"]:
            reasons += _check_video(
                os.path.join(pkg_dir, f"{camera}.mp4"), length, meta.get("camera_shapes", {}).get(camera)
            )
    return reasons


def _check_fields(meta: dict) -> list[str]:
    """Type errors in the fields the checks below read; a malformed package is rejected, not a crash."""
    reasons = []
    if not isinstance(meta["package_id"], str):
        reasons.append("package_id is not a string")
    if not isinstance(meta["success"], bool):
        reasons.append("success is not a boolean")
    length = meta["length"]
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        reasons.append(f"length {length!r} is not a positive integer")
    cameras = meta["cameras"]
    if not isinstance(cameras, list) or not cameras or not all(isinstance(c, str) for c in cameras):
        reasons.append("cameras is not a non-empty list of names")
    else:
        for camera in cameras:
            try:
                path_component(camera, "camera")
            except ValueError as exc:
                reasons.append(str(exc))
    hashes = meta["payload_sha256"]
    if not isinstance(hashes, dict) or not all(isinstance(v, str) for v in hashes.values()):
        reasons.append("payload_sha256 is not a mapping of file name to digest")
    shapes = meta.get("camera_shapes", {})
    if not isinstance(shapes, dict) or not all(
        isinstance(hw, list) and len(hw) == 2 and all(type(d) is int and d > 0 for d in hw) for hw in shapes.values()
    ):
        reasons.append("camera_shapes is not a mapping of camera to [height, width]")
    return reasons


def _check_frames(path: str, length: int) -> list[str]:
    reasons = []
    try:
        with np.load(path) as frames:
            arrays = {name: frames[name] for name in frames.files}
    except Exception as exc:  # noqa: BLE001 -- a corrupt archive is a rejection, not a crash
        return [f"frames.npz unreadable: {exc}"]
    for name in _PER_FRAME:
        if name not in arrays:
            reasons.append(f"frames.npz lacks {name}")
        elif arrays[name].ndim == 0:
            reasons.append(f"{name} is a scalar, not one row per frame")
        elif len(arrays[name]) != length:
            reasons.append(f"{name} has {len(arrays[name])} rows, episode length is {length}")
        elif arrays[name].dtype.kind == "f" and not np.isfinite(arrays[name]).all():
            reasons.append(f"{name} has non-finite values")
    ending = ("terminated", "truncated")
    reasons += [f"{name} is not boolean" for name in ending if name in arrays and arrays[name].dtype != bool]
    reasons += [f"{name} is not one flag per frame" for name in ending if name in arrays and arrays[name].ndim > 1]
    if reasons:
        return reasons
    done = arrays["terminated"] | arrays["truncated"]
    if not done[-1] or done[:-1].any() or (arrays["terminated"] & arrays["truncated"]).any():
        reasons.append("exactly the last frame must be terminated or truncated, and never both")
    return reasons


def _check_video(path: str, length: int, shape: list[int] | None) -> list[str]:
    """Count packets (one per frame: the encoder writes no B-frames) without decoding."""
    import av

    try:
        with av.open(path) as container:
            stream = container.streams.video[0]
            size = [stream.codec_context.height, stream.codec_context.width]
            packets = sum(1 for p in container.demux(stream) if p.size)
    except Exception as exc:  # noqa: BLE001 -- an undecodable stream is a rejection
        return [f"{os.path.basename(path)} unreadable: {exc}"]
    reasons = []
    if packets != length:
        reasons.append(f"{os.path.basename(path)} has {packets} frames, episode length is {length}")
    if shape is not None and size != list(shape):
        reasons.append(f"{os.path.basename(path)} is {size}, episode.json records {list(shape)}")
    return reasons


@dataclass
class Report:
    examined: int = 0
    filed: dict[str, int] = field(default_factory=lambda: {"success": 0, "failure": 0})
    quarantined: list[str] = field(default_factory=list)
    moved_elsewhere: int = 0

    def line(self) -> str:
        return (
            f"examined {self.examined}: filed success={self.filed['success']} failure={self.filed['failure']}, "
            f"quarantined {len(self.quarantined)}, moved by another pass {self.moved_elsewhere}"
        )


def reconcile(root: str, *, check_video: bool = True) -> Report:
    """One pass over the staged packages under ``root``."""
    report = Report()
    for task in sorted(os.listdir(root)):
        task_dir = os.path.join(root, task)
        if task.startswith("_") or task == FILED or not os.path.isdir(task_dir):
            continue
        for pid in sorted(os.listdir(task_dir)):
            pkg = os.path.join(task_dir, pid)
            if not os.path.exists(os.path.join(pkg, "READY")):
                continue  # not published
            report.examined += 1
            try:
                _file(root, task, pkg, report, check_video=check_video)
            except FileNotFoundError:
                if os.path.lexists(pkg):
                    raise
                report.moved_elsewhere += 1
    return report


def _file(root: str, task: str, pkg: str, report: Report, *, check_video: bool) -> None:
    """Validate one package and move it; raises ``FileNotFoundError`` if another pass moved it first."""
    pid = os.path.basename(pkg)
    reasons = validate_package(pkg, check_video=check_video)
    if reasons:
        _quarantine(root, task, pkg, reasons)
        report.quarantined.append(pid)
        return
    with open(os.path.join(pkg, "episode.json"), "rb") as f:
        outcome = "success" if json.load(f)["success"] else "failure"
    dest_parent = os.path.join(root, FILED, task, outcome)
    os.makedirs(dest_parent, exist_ok=True)
    if os.path.lexists(os.path.join(dest_parent, pid)):
        _quarantine(root, task, pkg, ["a package with this identity is already filed"])
        report.quarantined.append(pid)
        return
    open(os.path.join(pkg, "DONE"), "w").close()
    os.rename(pkg, os.path.join(dest_parent, pid))
    report.filed[outcome] += 1


def _quarantine(root: str, task: str, pkg: str, reasons: list[str]) -> None:
    dest = os.path.join(root, QUARANTINE, task, f"{os.path.basename(pkg)}-{int(time.time())}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    os.rename(pkg, dest)
    with open(f"{dest}.reason.json", "w", encoding="utf-8") as f:
        json.dump({"reasons": reasons}, f, indent=1)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Arms, sensors and pairs of one scoring run.

An *arm* is one model's read: a directory of KPI dumps (``*_radar_kpi.npz``), already decoded at the model's
density-matched cut-off (the directory holds the ``MANIFEST.json`` of that calibrated re-decode), or raw dumps that
the ``--decode-command`` turns into such a directory. A surround arm has one dump directory per radar sensor
(``front_center``, ``front_left``, ...); each (arm, sensor) is its own *unit* named ``ARM@SENSOR`` and is scored and
compared only with the same sensor of the control arm.

Command line: ``--arm NAME=DIR`` (``NAME`` may be ``ARM@SENSOR``), ``--pair A:B`` (A minus control B), or one JSON file::

    {"arms": {"A": "/dumps/a", "S": {"sensors": {"front_center": "/dumps/s_fc", "rear_left": "/dumps/s_rl"}}},
     "pairs": ["A:B", "S:T"]}
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SENSOR_SEP = "@"
ALL_GROUP = "all"  # group name of arms that have no sensors; a sensor may not use it
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")


@dataclass(frozen=True)
class Unit:
    """One scored point-set directory: an arm, or one sensor of a surround arm."""

    arm: str
    sensor: str | None
    dump_dir: Path

    @property
    def name(self) -> str:
        return self.arm if self.sensor is None else f"{self.arm}{SENSOR_SEP}{self.sensor}"


@dataclass(frozen=True)
class Plan:
    """The units to score and the (unit, control unit) pairs to compare; every pair is within one sensor."""

    units: tuple[Unit, ...]
    pairs: tuple[tuple[str, str], ...]

    def unit(self, name: str) -> Unit:
        for unit in self.units:
            if unit.name == name:
                return unit
        raise KeyError(f"no unit {name!r}; have {[u.name for u in self.units]}")

    def groups(self) -> dict[str, tuple[tuple[Unit, ...], tuple[tuple[str, str], ...]]]:
        """Units and pairs per sensor (``all`` for arms without sensors): one headline run each."""
        out: dict[str, tuple[tuple[Unit, ...], tuple[tuple[str, str], ...]]] = {}
        for sensor in dict.fromkeys(u.sensor for u in self.units):
            units = tuple(u for u in self.units if u.sensor == sensor)
            names = {u.name for u in units}
            out[ALL_GROUP if sensor is None else sensor] = (units, tuple(p for p in self.pairs if p[0] in names))
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "units": [{"arm": u.arm, "sensor": u.sensor, "dump_dir": str(u.dump_dir)} for u in self.units],
            "pairs": [list(p) for p in self.pairs],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Plan:
        units = tuple(Unit(u["arm"], u["sensor"], Path(u["dump_dir"])) for u in data["units"])
        return cls(units, tuple((p[0], p[1]) for p in data["pairs"]))


def _check_name(text: str, what: str) -> str:
    if not _NAME.fullmatch(text):
        raise ValueError(f"{what} {text!r} must match {_NAME.pattern} (it names files and Slurm jobs)")
    return text


def parse_arm(text: str) -> tuple[str, str | None, Path]:
    """``NAME=DIR`` or ``ARM@SENSOR=DIR`` -> (arm, sensor or None, dir)."""
    name, sep, directory = text.partition("=")
    if not sep or not name or not directory:
        raise ValueError(f"expected NAME=DIR or ARM@SENSOR=DIR, got {text!r}")
    arm, at, sensor = name.partition(SENSOR_SEP)
    _check_name(arm, "arm name")
    if at:
        _check_name(sensor, "sensor name")
        if sensor == ALL_GROUP:
            raise ValueError(f"sensor name {ALL_GROUP!r} is reserved (it names the group of arms without sensors)")
    return arm, (sensor if at else None), Path(directory)


def parse_pair(text: str) -> tuple[str, str]:
    """``A:B`` (A minus control B)."""
    a, sep, b = text.partition(":")
    if not sep or not a or not b or a == b:
        raise ValueError(f"expected two different arms as A:B, got {text!r}")
    return _check_name(a, "arm name"), _check_name(b, "arm name")


def load_spec_file(path: Path) -> tuple[list[str], list[str]]:
    """A JSON spec file (module docstring) -> (``--arm`` strings, ``--pair`` strings)."""
    data = json.loads(Path(path).read_text())
    arms = data.get("arms")
    if not isinstance(arms, dict) or not arms:
        raise ValueError(f"{path}: need a non-empty 'arms' object")
    out: list[str] = []
    for name, value in arms.items():
        if isinstance(value, str):
            out.append(f"{name}={value}")
        elif isinstance(value, dict) and isinstance(value.get("sensors"), dict) and value["sensors"]:
            out += [f"{name}{SENSOR_SEP}{sensor}={d}" for sensor, d in value["sensors"].items()]
        else:
            raise ValueError(f"{path}: arm {name!r} must be a directory or {{'sensors': {{SENSOR: DIR}}}}")
    return out, [str(p) for p in data.get("pairs", [])]


def build_plan(arm_args: Sequence[str], pair_args: Sequence[str]) -> Plan:
    """Validate the arms and expand every pair to one pair per sensor the two arms share."""
    units: list[Unit] = []
    for text in arm_args:
        arm, sensor, directory = parse_arm(text)
        units.append(Unit(arm, sensor, directory))
    if not units:
        raise ValueError("no arms given")
    names = [u.name for u in units]
    if len(set(names)) != len(names):
        raise ValueError(f"an arm (or sensor) is given twice: {sorted({n for n in names if names.count(n) > 1})}")
    sensors: dict[str, set[str | None]] = {}
    for u in units:
        sensors.setdefault(u.arm, set()).add(u.sensor)
    for arm, have in sensors.items():
        if None in have and len(have) > 1:
            raise ValueError(f"arm {arm!r} is given both with and without sensors")
    pairs: list[tuple[str, str]] = []
    for text in pair_args:
        a, b = parse_pair(text)
        for arm in (a, b):
            if arm not in sensors:
                raise ValueError(f"pair {text}: no arm {arm!r} (arms: {sorted(sensors)})")
        if sensors[a] != sensors[b]:
            raise ValueError(
                f"pair {text}: {a!r} and {b!r} have different sensors "
                f"({sorted(map(str, sensors[a]))} vs {sorted(map(str, sensors[b]))}); a pair compares like with like"
            )
        for sensor in sorted(sensors[a], key=str):
            pairs.append(tuple(Unit(arm, sensor, Path()).name for arm in (a, b)))  # type: ignore[arg-type]
    unique_pairs = tuple(dict.fromkeys(pairs))
    by_key: dict[str, tuple[str, str]] = {}
    for pair in unique_pairs:
        key = pair_key(*pair)  # the headline files and the summary store a pair under this key
        if key in by_key:
            raise ValueError(f"pairs {by_key[key]} and {pair} would both be stored as {key!r}; rename an arm")
        by_key[key] = pair
    return Plan(tuple(units), unique_pairs)


def pair_key(a: str, b: str) -> str:
    """The key under which ``dit_headline_kpi`` stores the pair (unit ``a`` minus control unit ``b``)."""
    return f"{a}-vs-{b}"


def decoded_dir(out_root: Path, unit: Unit) -> Path:
    return out_root / "decoded" / unit.name


def decode_argv(template: str, unit: Unit, out_dir: Path) -> list[str]:
    """``--decode-command`` split like a shell, then ``{arm}``, ``{sensor}``, ``{dump_dir}`` and ``{out_dir}`` filled in per argument (a path with spaces stays one argument).

    Lives here, not in ``phases``, so the submitting host can validate the command without the scoring stack."""
    values = {"arm": unit.arm, "sensor": unit.sensor or "", "dump_dir": str(unit.dump_dir), "out_dir": str(out_dir)}
    try:
        tokens = shlex.split(template)
        if not tokens:  # a blank command is truthy, so it would pass for "a decode command was given"
            raise ValueError(f"--decode-command {template!r} is empty: it names no program to run")
        argv = [token.format(**values) for token in tokens]
        if not argv[0]:  # a quoted '' parses as one empty token; so does a placeholder that expands to nothing
            raise ValueError(f"--decode-command {template!r} is empty: its program is an empty string after expansion")
        return argv
    except KeyError as e:
        raise ValueError(f"--decode-command uses unknown placeholder {e}; known: {sorted(values)}") from None

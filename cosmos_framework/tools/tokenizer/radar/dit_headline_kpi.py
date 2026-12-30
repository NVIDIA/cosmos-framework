# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Headline KPI of the camera-to-radar world model: Strict F1 divided by its real-vs-real ceiling, split by radar history.

The headline number of a model ("arm") is::

    headline = Strict F1 (generated scan vs real scan) / Strict F1 (previous real scan vs real scan)

Both F1s are pooled over every scored scan of a set of clips: ``F1 = 2 TP / (generated points + real points)`` on the
summed counts. The denominator, the *ceiling*, is what a perfect copy of the previous real scan scores against the
current real scan (after ego-motion correction), so 1.0 means "as close to the real scan as the radar is to itself".

Every clip of the held-out fixed-clip manifest carries the number of clean camera latents the model was conditioned
on (``camera_condition_latents``). A clip with 0 has no camera or radar history (the model generates from scratch);
a clip with 1 or more also has real radar scans before the scored window. The two groups have very different scores,
so every number is reported three times, in this order:

* ``no_prefix``: clips without radar history. This is the primary headline;
* ``prefix``: clips with radar history;
* ``all``: every clip (the pre-split headline).

Each subset pools the F1 *and* the ceiling over its own clips. A comparison of arm A with control B uses the clips
both arms scored, and its 95% CI comes from a paired drive bootstrap inside the subset: ``reps`` multinomial draws over
the subset's drives (a drive is the clip key up to its first ``_``), each clip weighted by its drive's draw count,
seeded so the CI is reproducible. The display floor (default: 1,000 scans, 100,000 real points, 50 clips and 50 drives
per arm) is checked per subset. A subset below it is never a result: the command line takes every Strict F1 number of
it (headline, F1, ceiling, precision, recall, persistent-point reads; for a pair also their differences, CIs and the
verdict) out of the main blocks (``null`` there, sample size and ``floor_ok`` false kept) and lists them in a separate
``appendix_below_floor`` section of the JSON and an "Appendix: not a result (below the display floor, or not at a calibrated cut-off)" section of the
table, each with its sample size.

Clip keys have the shape ``<drive>_<start>_<end>``; a key without it is an error, since the drive is the bootstrap
cluster and is counted for the floor.

Input: one directory of per-clip count files per arm. Each file is a JSON object with the clip ``key`` and pooled
counters named ``all|<name>``; this tool reads, for the chosen gate prefix ``G``::

    all|scans                                         scored scans of the clip
    all|G_dit_tp, all|G_dit_npred, all|G_dit_ngt      generated vs real: matched pairs, generated points, real points
    all|G_C_tp, all|G_C_npred, all|G_C_ngt            previous real scan vs real scan (the ceiling), same counters

The gate prefix ``G`` names the Strict F1 gate the counts were made with (:data:`GATE_METRICS`): ``v`` for gate v2,
``sn_snrrange_sd``, the official gate and the default; ``s`` for gate v1, ``sn_osnr_sd``, the official gate until gate
v2 (kept so the numbers published under it stay reproducible with ``--gate s``). The ceiling is scored with the same
gate as the model, so it moves with the gate. A count file may also name its gate (``gate_metric``); one that names a
different gate than ``G`` is refused.

``C`` names the ceiling definition (``--ceiling``, see ``evaluation/calibration.py``): ``lag1v2`` for
``ceiling_v2`` (the default from 2026-11-05: yaw, sensor-time step, movers' Doppler re-wrapped) and ``lag1`` for
``ceiling_v1`` (every number published before; kept so those stay reproducible).

Optional secondary read, persistent points (``calibration.persistent_counts_v2``; ceiling_v2 only). When every count
file of an arm also has, for both sides S in (dit, lag1v2)::

    all|G_S_pers_scans, all|G_S_pers_ngt, all|G_S_pers_ngt_p, all|G_S_pers_npred, all|G_S_pers_tp_p, all|G_S_pers_tp_np

the arm also reports ``persistent_recall`` (recall on real points the next real scan sees again) and
``persistent_f1`` (its F1 with "don't care" precision), each divided by the ceiling's, plus ``persistent_share``
(persistent / real points). Pairs compare them when both arms have them. The headline and its verdict never use them.

usage:
    python -m cosmos_framework.tools.tokenizer.radar.dit_headline_kpi \\
        --manifest FIXED-CLIP-MANIFEST.json --counts V1=/path/v1 --counts NEW=/path/new --pair NEW:V1 \\
        [--cutoff-manifest NEW=/path/redecode/new/density/MANIFEST.json] [--gate v] [--ceiling ceiling_v2] [--reps 2000] [--seed 0]
        [--out headline.json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_framework.evaluation.tokenizer.radar.calibration import (
    CEILING_DEFINITIONS,
    CEILING_V1,
    CEILING_V2,
    DEFAULT_CEILING,
    DOPPLER_GATE_VELOCITY,
    DOPPLER_GATE_VELOCITY_FIELD,
    MOTION_ENTRY_FIELD,
    OFFICIAL_METRIC,
    PERSISTENT_FIELDS,
    f1,
    persistent_scores,
)

SUBSETS: dict[str, Callable[[int], bool]] = {
    "no_prefix": lambda history: history == 0,
    "prefix": lambda history: history > 0,
    "all": lambda history: True,
}
SUBSET_LABELS = {"no_prefix": "No radar history", "prefix": "With radar history", "all": "All clips"}
PRIMARY_SUBSET = "no_prefix"
HISTORY_FIELD = "camera_condition_latents"
# Counter prefix of each official Strict F1 gate, current and old (sensor_noise.GATE_VERSIONS): gate v2 and gate v1.
GATE_METRICS = {"v": "sn_snrrange_sd", "s": "sn_osnr_sd"}
DEFAULT_GATE = "v"  # counter prefix of the official Strict F1 gate (calibration.OFFICIAL_METRIC, gate v2)
GATE_METRIC_FIELD = "gate_metric"  # the gate a count file was made with, when it records one
assert GATE_METRICS[DEFAULT_GATE] == OFFICIAL_METRIC
METRICS = ("headline", "f1", "ceiling", "precision", "recall")
SECONDARY_METRICS = ("persistent_recall", "persistent_f1", "persistent_share")  # optional; never part of the headline
CEILING_COUNTERS = {CEILING_V1: "lag1", CEILING_V2: "lag1v2"}  # counter side of each ceiling definition
assert set(CEILING_COUNTERS) == set(CEILING_DEFINITIONS)
_EPS = 1e-12


@dataclass(frozen=True)
class Floor:
    """Smallest sample a subset must have, per arm, before its number is shown as a result."""

    scans: int = 1000
    real_points: int = 100_000
    clips: int = 50
    # The CIs resample drives, so the number of independent drives bounds what a CI can show: many clips of a few drives
    # pass the other floors yet give a near-zero-width interval.
    drives: int = 50


# The display floor every result must meet. The command lines can only raise it (--min-*), never lower it.
DISPLAY_FLOOR = Floor()


def add_floor_arguments(parser: argparse.ArgumentParser) -> None:
    """``--min-scans``, ``--min-real-points``, ``--min-clips``, ``--min-drives``: a stricter floor (never a lower one)."""
    for field in fields(Floor):
        parser.add_argument(
            f"--min-{field.name.replace('_', '-')}",
            type=int,
            default=None,
            help=f"raise the floor's {field.name.replace('_', ' ')} (default and minimum: the display floor)",
        )


def floor_from_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Floor:
    """The floor of a command line: :data:`DISPLAY_FLOOR`, raised where ``--min-*`` asks; lowering it is refused."""
    values = {}
    for field in fields(Floor):
        minimum = getattr(DISPLAY_FLOOR, field.name)
        value = getattr(args, f"min_{field.name}")
        if value is not None and value < minimum:
            parser.error(f"--min-{field.name.replace('_', '-')} {value} is below the display floor ({minimum})")
        values[field.name] = minimum if value is None else value
    return Floor(**values)


def counter_names(gate: str, ceiling: str = DEFAULT_CEILING) -> tuple[str, ...]:
    """The pooled counters the headline needs, for gate prefix ``gate`` and ceiling definition ``ceiling``."""
    sides = [f"all|{gate}_{side}_{n}" for side in ("dit", CEILING_COUNTERS[ceiling]) for n in ("tp", "npred", "ngt")]
    return ("all|scans", *sides)


def persistent_counter_names(gate: str, ceiling: str = DEFAULT_CEILING) -> tuple[str, ...]:
    """The optional persistent-point counters (both sides); empty for a ceiling without them (``ceiling_v1``)."""
    if ceiling != CEILING_V2:
        return ()
    return tuple(f"all|{gate}_{side}_{f}" for side in ("dit", CEILING_COUNTERS[ceiling]) for f in PERSISTENT_FIELDS)


def drive_of(key: str) -> str:
    """Bootstrap cluster of a clip: its drive, the clip key up to the first ``_``.

    The key must have the shape ``<drive>_<start>_<end>`` (non-empty parts). Any other key is an error: it would make
    every clip its own drive, or put every clip into one, and so give a wrong CI and drive count.
    """
    parts = key.split("_")
    if len(parts) < 3 or not all(parts):
        raise ValueError(f"clip key {key!r} does not have the shape '<drive>_<start>_<end>'")
    return parts[0]


def _first_few(items: Sequence[str], n: int = 4) -> str:
    """The first ``n`` of ``items`` and how many more there are (an error message stays readable)."""
    return ", ".join(items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")


def count_errors(row: Mapping[str, float], gate: str, ceiling: str = DEFAULT_CEILING) -> list[str]:
    """Why ``row``'s counters cannot come from a one-to-one point match (empty when they can).

    Every counter is a finite, non-negative whole count; each side's matches fit within its generated and real points; and
    the optional persistent split fits within those too. The count writer is outside this module, so its output is
    checked before a KPI is reported from it.
    """
    # every counter is a count: finite, non-negative and whole (a fractional scan count would count as a scored clip)
    errors = [f"{n} = {v:g}" for n, v in row.items() if not (np.isfinite(v) and v >= 0 and float(v).is_integer())]
    if errors:
        return [f"counters that are not whole non-negative counts: {_first_few(errors)}"]
    # a record without a scored scan has no points or matches either: one with counters would add points to the
    # floor and the headline while counting as no clip
    if row["all|scans"] == 0:
        nonzero = [f"{n} = {v:g}" for n, v in row.items() if n != "all|scans" and v != 0]
        if nonzero:
            return [f"no scored scan, but nonzero counters: {_first_few(nonzero)}"]
    for side in ("dit", CEILING_COUNTERS[ceiling]):
        tp, n_pred, n_gt = (row[f"all|{gate}_{side}_{n}"] for n in ("tp", "npred", "ngt"))
        if tp > min(n_pred, n_gt):
            errors.append(f"{side}: {tp:g} matches for {n_pred:g} generated and {n_gt:g} real points")
        pers = {f: row.get(f"all|{gate}_{side}_pers_{f}") for f in ("ngt", "ngt_p", "npred", "tp_p", "tp_np")}
        if None in pers.values():
            continue
        if not pers["tp_p"] <= pers["ngt_p"] <= pers["ngt"] or pers["tp_p"] + pers["tp_np"] > min(
            pers["npred"], pers["ngt"]
        ):
            errors.append(f"{side}: persistent counters {pers} do not fit a one-to-one match")
        # the read is the headline's own match on a subset of its scans (calibration.persistent_counts_v2), so it
        # cannot have more scans, real or generated points, or matches than the headline; and a match on a
        # non-persistent real point needs a non-persistent real point
        scans = row.get(f"all|{gate}_{side}_pers_scans")
        if scans is not None and scans > row["all|scans"]:
            errors.append(f"{side}: {scans:g} persistent-read scans for {row['all|scans']:g} scored scans")
        # likewise a read without a scan has no points or matches: such counters would add persistent clips, drives
        # and points to the read's own floor
        if scans == 0 and any(v != 0 for v in pers.values()):
            nonzero = [f"pers_{name} = {v:g}" for name, v in pers.items() if v != 0]
            errors.append(f"{side}: no persistent-read scan, but nonzero persistent counters: {_first_few(nonzero)}")
        if pers["ngt"] > n_gt:
            errors.append(f"{side}: {pers['ngt']:g} persistent-read real points for {n_gt:g} real points")
        if pers["npred"] > n_pred:
            errors.append(f"{side}: {pers['npred']:g} persistent-read generated points for {n_pred:g} generated points")
        if pers["tp_p"] + pers["tp_np"] > tp:
            errors.append(f"{side}: {pers['tp_p'] + pers['tp_np']:g} persistent-read matches for {tp:g} matches")
        if pers["tp_np"] > pers["ngt"] - pers["ngt_p"]:
            errors.append(
                f"{side}: {pers['tp_np']:g} matches on non-persistent points for "
                f"{pers['ngt'] - pers['ngt_p']:g} non-persistent real points"
            )
    # the persistent population (scans, real and persistent real points) is the real data's: the same on both sides
    sides = ("dit", CEILING_COUNTERS[ceiling])
    for field in ("scans", "ngt", "ngt_p"):
        values = [row.get(f"all|{gate}_{side}_pers_{field}") for side in sides]
        if None not in values and values[0] != values[1]:
            errors.append(
                f"persistent {field} differs between the model ({values[0]:g}) and the ceiling ({values[1]:g})"
            )
    return errors


def count_record(data: Mapping[str, Any], gate: str, ceiling: str = DEFAULT_CEILING) -> dict[str, float]:
    """One clip's headline counters from a count record, or ``ValueError`` (the reason; the caller names the record).

    The record needs every counter of :func:`counter_names`, and the persistent-point counters all or none; each must be
    a number (:func:`count_errors` then checks them), and the model and the ceiling must count the same real points.
    :func:`load_counts` reads count files with it, and RadarBench's comparison the per-clip counts of its result files,
    so both refuse the same records.
    """
    recorded = data.get(GATE_METRIC_FIELD)
    if recorded is not None and gate in GATE_METRICS and recorded != GATE_METRICS[gate]:
        other = next((g for g, metric in GATE_METRICS.items() if metric == recorded), None)
        raise ValueError(
            f"counted with the gate {recorded!r}, not {GATE_METRICS[gate]!r} (gate prefix {gate!r})"
            + (f"; pass --gate {other}" if other else "")
        )
    need = counter_names(gate, ceiling)
    optional = persistent_counter_names(gate, ceiling)
    missing = [n for n in need if n not in data]
    if missing:
        hint = (
            f"; prefix {other!r} = {GATE_METRICS[other]} is there: re-count with the gate, or pass --gate {other}"
            if (other := next((g for g in GATE_METRICS if g != gate and f"all|{g}_dit_tp" in data), None))
            else ""
        )
        raise ValueError(
            f"missing counters {missing} (counts not computed for gate {gate!r} and ceiling {ceiling!r}){hint}"
        )
    present = [n in data for n in optional]
    if any(present) and not all(present):
        raise ValueError(f"some but not all persistent-point counters {list(optional)}")
    names = (*need, *(optional if optional and all(present) else ()))
    not_numbers = [
        f"{n} = {data[n]!r}" for n in names if isinstance(data[n], bool) or not isinstance(data[n], int | float)
    ]
    if not_numbers:
        raise ValueError(f"counters that are not numbers: {_first_few(not_numbers)}")
    row = {n: float(data[n]) for n in names}
    impossible = count_errors(row, gate, ceiling)
    if impossible:
        raise ValueError(f"impossible counts: {'; '.join(impossible)}")
    dit_real, ceiling_real = (row[f"all|{gate}_{side}_ngt"] for side in ("dit", CEILING_COUNTERS[ceiling]))
    if dit_real != ceiling_real:
        raise ValueError(
            f"{dit_real:g} real points on the model side but {ceiling_real:g} on the {ceiling} side; both must count "
            "the same scored real scans"
        )
    return row


class MixedDopplerGateError(ValueError):
    """Count files or arms scored with different Doppler gates: not comparable, whatever the entry point."""


class LabelledCounts(dict[str, dict[str, float]]):
    """One arm's ``{clip key: {counter: value}}`` carrying the Doppler gate its count files were scored with, so the
    label travels with the counts into :func:`score` whichever way the caller gets there (the CLI or Python)."""

    doppler_gate: str
    motion_entries: dict[str, str | None]

    def __init__(
        self,
        rows: Mapping[str, dict[str, float]],
        doppler_gate: str,
        motion_entries: Mapping[str, str | None] | None = None,
    ) -> None:
        super().__init__(rows)
        self.doppler_gate = doppler_gate
        # clip key -> SHA-256 of the motion cache entry its count file recorded (None: not recorded, e.g. a file
        # written before the field existed)
        self.motion_entries = dict(motion_entries or {})


def _doppler_gate_of(data: Mapping[str, Any], path: Path) -> str:
    """The Doppler gate a count file records: ``ego_speed`` when it does not say (written before the field existed)."""
    value = data.get(DOPPLER_GATE_VELOCITY_FIELD, DOPPLER_GATE_VELOCITY[False])
    if value not in DOPPLER_GATE_VELOCITY.values():
        raise ValueError(f"{path}: {DOPPLER_GATE_VELOCITY_FIELD} = {value!r}")
    return str(value)


def load_counts_and_gate(directory: Path, gate: str, ceiling: str = DEFAULT_CEILING) -> tuple[LabelledCounts, str]:
    """``({clip key: {counter: value}}, Doppler gate)`` from every ``*.json`` under ``directory`` (searched recursively).

    Each file is read once and its counters and Doppler gate come from that same read, so the label always describes
    the counts it is returned with (two reads of a directory that is being written to could disagree). A
    ``ValueError`` when the files of one arm record different gates (:func:`doppler_gate_velocity`)."""
    optional = persistent_counter_names(gate, ceiling)
    with_optional: list[bool] = []
    rows: dict[str, dict[str, float]] = {}
    motion_entries: dict[str, str | None] = {}
    seen: dict[str, Path] = {}
    for path in sorted(Path(directory).rglob("*.json")):
        data = json.loads(path.read_text())
        seen.setdefault(_doppler_gate_of(data, path), path)
        key = data.get("key")
        if not isinstance(key, str):
            raise ValueError(f"{path}: no clip 'key'")
        if key in rows:
            raise ValueError(f"{path}: clip {key} appears twice under {directory}")
        try:
            drive_of(key)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
        try:
            row = count_record(data, gate, ceiling)
        except ValueError as error:
            raise ValueError(f"{path}: clip {key}: {error}") from None
        with_optional.append(bool(optional) and all(n in row for n in optional))
        rows[key] = row
        entry = data.get(MOTION_ENTRY_FIELD)
        motion_entries[key] = entry.get("sha256") if isinstance(entry, dict) else None
    if not rows:
        raise ValueError(f"no count files (*.json) under {directory}")
    if len(seen) > 1:
        raise MixedDopplerGateError(
            f"{directory}: count files scored with different Doppler gates ({', '.join(f'{v}: {p}' for v, p in seen.items())})"
        )
    if any(with_optional) and not all(with_optional):
        # the secondary read must cover the same clips as the headline: drop it rather than mix clip sets
        rows = {k: {n: v for n, v in r.items() if n not in optional} for k, r in rows.items()}
    doppler_gate = next(iter(seen))
    return LabelledCounts(rows, doppler_gate, motion_entries), doppler_gate


def load_counts(directory: Path, gate: str, ceiling: str = DEFAULT_CEILING) -> LabelledCounts:
    """``{clip key: {counter: value}}`` from every ``*.json`` under ``directory`` (searched recursively), labelled with
    the arm's Doppler gate (``.doppler_gate``): :func:`score` refuses arms whose labels differ.

    Use :func:`load_counts_and_gate` when the label is needed beside the counts: it comes from the same read."""
    return load_counts_and_gate(directory, gate, ceiling)[0]


def doppler_gate_velocity(directory: Path) -> str:
    """Which sensor motion the gate's Doppler half-width read in an arm's count files (``calibration``'s
    ``DOPPLER_GATE_VELOCITY``): ``ego_speed`` for a file that does not say (written before the field existed), and a
    ``ValueError`` when the files of one arm disagree. Reads the directory again: to label counts just loaded, take the
    gate from :func:`load_counts_and_gate` instead."""
    seen: dict[str, Path] = {}
    for path in sorted(Path(directory).rglob("*.json")):
        seen.setdefault(_doppler_gate_of(json.loads(path.read_text()), path), path)
    if len(seen) > 1:
        raise MixedDopplerGateError(
            f"{directory}: count files scored with different Doppler gates ({', '.join(f'{v}: {p}' for v, p in seen.items())})"
        )
    return next(iter(seen), DOPPLER_GATE_VELOCITY[False])


def check_same_doppler_gate(arm_gates: Mapping[str, str]) -> str:
    """The one Doppler gate every arm was scored with; a ``ValueError`` when arms differ (different KPI definitions
    are not comparable, whatever the entry point)."""
    if len(set(arm_gates.values())) > 1:
        raise MixedDopplerGateError(
            f"arms scored with different Doppler gates ({DOPPLER_GATE_VELOCITY_FIELD}): {dict(arm_gates)}"
        )
    return next(iter(arm_gates.values()), DOPPLER_GATE_VELOCITY[False])


def arm_doppler_gates(
    counts: Mapping[str, Mapping[str, Mapping[str, float]]], doppler_gates: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Arm -> the Doppler gate its counts were scored with, for the arms of :func:`score`.

    From ``doppler_gates`` when given, which must name exactly the arms of ``counts`` (a partial map would let an
    unlabelled arm pass) and fills in the label of arms that carry none; it never overrides a label recorded with the
    counts (:class:`LabelledCounts`): a map value that contradicts one is refused. Without a map, from each arm's own
    label (:class:`LabelledCounts`). Counts that no arm labels (built
    by hand, not read from count files) give an empty map; a mix of labelled and unlabelled arms is refused, since the
    unlabelled one cannot be checked."""
    if doppler_gates is not None:
        if set(doppler_gates) != set(counts):
            raise ValueError(
                f"doppler_gates names {sorted(doppler_gates)} but the arms are {sorted(counts)}: label every arm"
            )
        for arm, rows in counts.items():
            if isinstance(rows, LabelledCounts) and rows.doppler_gate != doppler_gates[arm]:
                raise MixedDopplerGateError(
                    f"arm {arm!r}: doppler_gates says {doppler_gates[arm]!r} but its counts were scored with "
                    f"{rows.doppler_gate!r}; a map cannot override the recorded label"
                )
        return dict(doppler_gates)
    labels = {arm: rows.doppler_gate for arm, rows in counts.items() if isinstance(rows, LabelledCounts)}
    if labels and len(labels) != len(counts):
        raise ValueError(
            f"arms {sorted(set(counts) - set(labels))} carry no Doppler gate label while {sorted(labels)} do: "
            "load every arm with load_counts (or pass doppler_gates for all of them)"
        )
    return labels


def motion_entry_mismatches(
    arms: Mapping[str, Mapping[str, str | None]], clips: Sequence[str] | None = None
) -> dict[str, Any]:
    """Clips on which the given arms used different per-clip motion cache entries (``arm -> clip -> entry hash``).

    Only clips scored by at least two of the arms count. ``mismatched`` maps such a clip to ``{arm: entry hash or
    None}`` when the arms' recorded entries differ, or when some arm recorded none while another did (the motion of
    that arm cannot be verified); ``unrecorded`` counts the shared clips on which no arm recorded an entry (count
    files written before the field existed) and ``unrecorded_clips`` lists them: the arms may agree there, but the
    motion cannot be verified. ``clips`` restricts the check (a pair's shared clips)."""
    per_clip: dict[str, dict[str, str | None]] = {}
    for arm, entries in arms.items():
        for clip, entry in entries.items():
            if clips is None or clip in clips:
                per_clip.setdefault(clip, {})[arm] = entry
    shared = {clip: by_arm for clip, by_arm in per_clip.items() if len(by_arm) > 1}
    mismatched = {
        clip: by_arm
        for clip, by_arm in sorted(shared.items())
        if len(set(by_arm.values())) > 1 and any(value is not None for value in by_arm.values())
    }
    unrecorded_clips = sorted(
        clip for clip, by_arm in shared.items() if all(value is None for value in by_arm.values())
    )
    return {
        "shared_clips": len(shared),
        "mismatched": mismatched,
        "unrecorded": len(unrecorded_clips),
        "unrecorded_clips": unrecorded_clips,
    }


def motion_entry_check(
    counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    pairs: Sequence[tuple[str, str]],
    shared_clips: Mapping[str, Sequence[str]],
    ceiling: str,
    doppler_gates: Mapping[str, str],
) -> dict[str, Any] | None:
    """Do the compared arms read one motion per shared clip? ``None`` when the read does not use the fitted motion
    (``ceiling_v1`` with the ``ego_speed`` Doppler gate), so older count files compare exactly as before.

    Otherwise ``{"side_by_side": ..., "pairs": {pair: ...}}``, each a :func:`motion_entry_mismatches` result: the
    side-by-side one over all arms, a pair's over the clips the pair shares. A plain arm (not :class:`LabelledCounts`)
    counts as recording no entry; counts that no arm records are not checked. This is a warning, never a refusal: older files record no entry."""
    uses_motion = ceiling == CEILING_V2 or DOPPLER_GATE_VELOCITY[True] in set(doppler_gates.values())
    labelled = {arm: rows.motion_entries for arm, rows in counts.items() if isinstance(rows, LabelledCounts)}
    # Only when some arm carries recorded provenance: a plain arm (hand-built counts, labelled through
    # ``doppler_gates``) has no recorded entry, so its motion is unverified beside one that does; counts that no arm
    # records are not checked, as before.
    recorded = any(entry is not None for entries in labelled.values() for entry in entries.values())
    if not uses_motion or not labelled or (len(labelled) != len(counts) and not recorded):
        return None
    labelled = {
        arm: labelled.get(arm) or {clip: None for clip in rows}
        if not isinstance(rows, LabelledCounts)
        else labelled[arm]
        for arm, rows in counts.items()
    }
    by_pair = {
        f"{a}-vs-{b}": motion_entry_mismatches({a: labelled[a], b: labelled[b]}, shared_clips[f"{a}-vs-{b}"])
        for a, b in pairs
    }
    return {"side_by_side": motion_entry_mismatches(labelled), "pairs": by_pair}


def format_motion_entry_warnings(check: Mapping[str, Any] | None) -> list[str]:
    """Loud WARNING lines for :func:`motion_entry_check` (empty when every shared clip agrees or the read is exempt)."""
    if not check:
        return []
    lines: list[str] = []
    for scope, block in [
        ("side by side", check["side_by_side"]),
        *((f"pair {k}", v) for k, v in check["pairs"].items()),
    ]:
        mismatched = block["mismatched"]
        if mismatched:
            lines.append(
                f"WARNING: {scope}: the compared arms used different radar-motion cache entries on {len(mismatched)} of "
                f"{block['shared_clips']} shared clips, so their ceilings and Doppler gates are not on one motion: "
                "scores of identical predictions can differ. Re-count every arm against one --motion-cache. Clips (arm: "
                "entry hash, '-' = not recorded):"
            )
            for clip, by_arm in mismatched.items():
                lines.append(f"  {clip}: " + ", ".join(f"{arm}: {(h or '-')[:12]}" for arm, h in by_arm.items()))
        unverified = block["unrecorded_clips"]
        if unverified:
            lines.append(
                f"WARNING: {scope}: no arm recorded its motion cache entry on {len(unverified)} of "
                f"{block['shared_clips']} shared clips (count files written before the field existed), so one motion "
                "per clip cannot be verified there. Clips:"
            )
            lines.extend(f"  {clip}" for clip in unverified)
    return lines


def load_history(manifest: Path, field: str = HISTORY_FIELD) -> dict[str, int]:
    """``{clip key: number of clean history latents}`` from a fixed-clip manifest (``entries[*].key`` / ``field``)."""
    entries = json.loads(Path(manifest).read_text())["entries"]
    history = {e["key"]: int(e[field]) for e in entries}
    for key in history:
        try:
            drive_of(key)
        except ValueError as error:
            raise ValueError(f"{manifest}: {error}") from None
    return history


def subset_keys(keys: Sequence[str], history: Mapping[str, int], subset: str) -> list[str]:
    """Sorted clip keys of ``subset``. A key missing from the manifest is an error, never silently dropped."""
    unknown = [k for k in keys if k not in history]
    if unknown:
        raise KeyError(f"{len(unknown)} clip keys are not in the manifest, e.g. {unknown[:2]}")
    keep = SUBSETS[subset]
    return sorted(k for k in keys if keep(history[k]))


def pooled(rows: Mapping[str, Mapping[str, float]], keys: Sequence[str], weights: np.ndarray | None = None) -> dict:
    """Counters summed over ``keys``; with ``weights`` (reps x clips), one weighted sum per bootstrap rep."""
    names = sorted(next(iter(rows.values())))
    matrix = np.array([[rows[k][n] for n in names] for k in keys], dtype=np.float64).reshape(len(keys), len(names))
    sums = matrix.sum(0) if weights is None else weights @ matrix
    return {n: sums[..., i] for i, n in enumerate(names)}


def headline_metrics(sums: Mapping[str, Any], gate: str, ceiling_def: str = DEFAULT_CEILING) -> dict[str, Any]:
    """Strict F1, ceiling, headline (= F1 / ceiling), precision and recall from pooled counters."""
    tp, n_pred, n_gt = (sums[f"all|{gate}_dit_{n}"] for n in ("tp", "npred", "ngt"))
    score = f1(tp, n_pred, n_gt)
    side = CEILING_COUNTERS[ceiling_def]
    ceiling = f1(*(sums[f"all|{gate}_{side}_{n}"] for n in ("tp", "npred", "ngt")))
    with np.errstate(
        divide="ignore", invalid="ignore"
    ):  # a zero ceiling gives inf / nan; callers decide what that means
        headline = score / ceiling
    out = {
        "headline": headline,
        "f1": score,
        "ceiling": ceiling,
        "precision": tp / np.maximum(n_pred, _EPS),
        "recall": tp / np.maximum(n_gt, _EPS),
    }
    names = persistent_counter_names(gate, ceiling_def)
    if names and all(n in sums for n in names):
        model, ref = (
            persistent_scores(*(sums[f"all|{gate}_{s}_pers_{f}"] for f in ("ngt_p", "npred", "tp_p", "tp_np")))
            for s in ("dit", side)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            out["persistent_recall"] = model["recall"] / ref["recall"]
            out["persistent_f1"] = model["f1_dc"] / ref["f1_dc"]
        out["persistent_share"] = sums[f"all|{gate}_dit_pers_ngt_p"] / np.maximum(
            sums[f"all|{gate}_dit_pers_ngt"], _EPS
        )
    return out


def point_metrics(
    rows: Mapping[str, Mapping[str, float]],
    keys: Sequence[str],
    gate: str,
    ceiling: str = DEFAULT_CEILING,
    *,
    allow_zero_ceiling: bool = False,
) -> dict[str, float | None]:
    """:func:`headline_metrics` over ``keys``.

    A zero ceiling (no real-vs-real match at all) makes the headline undefined: an error, or with
    ``allow_zero_ceiling`` a ``None`` headline next to the still-defined F1, precision and recall.
    A secondary read that is undefined over ``keys`` (e.g. the ceiling matches no persistent point) is ``None``; it
    never stops the headline from being reported.
    """
    m = headline_metrics(pooled(rows, keys), gate, ceiling)
    if not m["ceiling"] > 0 and not allow_zero_ceiling:
        raise ValueError(
            f"the ceiling is zero over {len(keys)} clips (e.g. {list(keys)[:2]}): the headline is undefined"
        )
    undefined = {"headline"} if not m["ceiling"] > 0 else set()
    return {
        k: (None if k in undefined or (k in SECONDARY_METRICS and not np.isfinite(v)) else float(v))
        for k, v in m.items()
    }


def sample_size(rows: Mapping[str, Mapping[str, float]], keys: Sequence[str], gate: str, floor: Floor) -> dict:
    """Clips, drives, scored scans and real points of ``keys``, and whether they meet ``floor``.

    Only clips with at least one scored scan count as clips and drives: a record whose counters are all zero adds no
    data, so it must not help a handful of real clips past the clip and drive floors.
    """
    sums = pooled(rows, keys) if keys else {"all|scans": 0.0, f"all|{gate}_dit_ngt": 0.0}
    scored = [k for k in keys if rows[k]["all|scans"] > 0]
    out = {
        "clips": len(scored),
        "drives": len({drive_of(k) for k in scored}),
        "scans": int(sums["all|scans"]),
        "real_points": int(sums[f"all|{gate}_dit_ngt"]),
    }
    out["floor_ok"] = all(out[name] >= minimum for name, minimum in asdict(floor).items())
    return out


def persistent_sample_size(
    rows: Mapping[str, Mapping[str, float]], keys: Sequence[str], gate: str, floor: Floor
) -> dict[str, Any] | None:
    """The sample of the persistent-point read of ``keys`` (``None`` without its counters).

    The read has its own population: the scans that have a next real scan, and on them the *persistent* real points
    its recall and F1 are computed on. So it meets the floor, or not, on its own clips, drives and scans, and on its
    persistent real points (``real_points``; ``real_points_on_its_scans`` counts every real point of those scans).
    """
    scans = f"all|{gate}_dit_pers_scans"
    if not keys or scans not in rows[keys[0]]:
        return None
    # the read's clips and drives are those that hold persistent real points (as the sweep's point sets do)
    covered = [k for k in keys if rows[k][f"all|{gate}_dit_pers_ngt_p"] > 0]
    out = {
        "clips": len(covered),
        "drives": len({drive_of(k) for k in covered}),
        "scans": int(sum(rows[k][scans] for k in covered)),
        "real_points": int(sum(rows[k][f"all|{gate}_dit_pers_ngt_p"] for k in covered)),
        "real_points_on_its_scans": int(sum(rows[k][f"all|{gate}_dit_pers_ngt"] for k in covered)),
    }
    out["floor_ok"] = all(out[name] >= minimum for name, minimum in asdict(floor).items())
    return out


def bootstrap_weights(keys: Sequence[str], reps: int, seed: int) -> np.ndarray:
    """(reps x clips) clip weights: each rep draws the drives with replacement (multinomial), a clip takes its drive's count."""
    drives = sorted({drive_of(k) for k in keys})
    index = {d: i for i, d in enumerate(drives)}
    columns = np.array([index[drive_of(k)] for k in keys], dtype=np.int64)
    draws = np.random.default_rng(seed).multinomial(len(drives), np.full(len(drives), 1.0 / len(drives)), size=reps)
    return draws[:, columns].astype(np.float64)


def other_real_scan_clips(
    rows_a: Mapping[str, Mapping[str, float]],
    rows_b: Mapping[str, Mapping[str, float]],
    keys: Sequence[str],
    gate: str,
    ceiling: str = DEFAULT_CEILING,
) -> int:
    """Clips of ``keys`` that the two arms scored on other real scans.

    Real points and the ceiling (previous real scan vs real scan) do not depend on the model, so two arms on the same
    real scans have the same counters for them; a difference means other real scans (e.g. host vs sensor time base).
    """
    fields = (f"all|{gate}_dit_ngt", *(n for n in counter_names(gate, ceiling) if "_dit_" not in n))
    return sum(any(rows_a[k][n] != rows_b[k][n] for n in fields) for k in keys)


def verdict(ci95: Sequence[float] | None) -> str | None:
    """``A higher`` / ``B higher`` when the 95% CI of A - B excludes 0, else ``n.s.`` (not significant).

    ``None`` when there is no CI (no bootstrap rep defined the difference).
    """
    if ci95 is None:
        return None
    return "A higher" if ci95[0] > 0 else ("B higher" if ci95[1] < 0 else "n.s.")


def compare(
    rows_a: Mapping[str, Mapping[str, float]],
    rows_b: Mapping[str, Mapping[str, float]],
    keys: Sequence[str],
    gate: str,
    reps: int,
    seed: int,
    ceiling: str = DEFAULT_CEILING,
    *,
    allow_zero_ceiling: bool = False,
) -> dict[str, dict[str, Any]]:
    """Paired A - B on the shared ``keys``: both values, the difference and its 95% drive-bootstrap CI, per metric.

    With ``allow_zero_ceiling``, an arm whose ceiling is zero over ``keys`` keeps its F1, precision and recall
    differences, and its undefined headline difference is ``None`` (see :func:`point_metrics`).

    Counts that record their Doppler gate (:class:`LabelledCounts`, from :func:`load_counts`) must record the same one:
    different gates are different KPI definitions, so a Python call is refused like :func:`score` and the CLI
    (:class:`MixedDopplerGateError`). Hand-built counts that no side labels are compared as before.
    """
    labels = {
        side: rows.doppler_gate for side, rows in (("A", rows_a), ("B", rows_b)) if isinstance(rows, LabelledCounts)
    }
    if len(labels) == 1:
        raise ValueError(
            f"side {next(iter(labels))} carries a Doppler gate label ({DOPPLER_GATE_VELOCITY_FIELD}) but the other does "
            "not, so the pair cannot be checked: load both with load_counts, or label neither"
        )
    check_same_doppler_gate(labels)
    weights = bootstrap_weights(keys, reps, seed)
    point_a, point_b = (
        point_metrics(rows, keys, gate, ceiling, allow_zero_ceiling=allow_zero_ceiling) for rows in (rows_a, rows_b)
    )
    boot_a = headline_metrics(pooled(rows_a, keys, weights), gate, ceiling)
    boot_b = headline_metrics(pooled(rows_b, keys, weights), gate, ceiling)
    out: dict[str, dict[str, Any]] = {}
    for name in (*METRICS, *(m for m in SECONDARY_METRICS if m in point_a and m in point_b)):
        a, b = point_a[name], point_b[name]
        if a is None or b is None:  # an undefined read (a secondary one, or a zero-ceiling headline): no difference
            out[name] = {"a": a, "b": b, "diff": None, "ci95": None}
            continue
        with np.errstate(invalid="ignore"):  # inf - inf where both resampled ceilings are zero
            diff = boot_a[name] - boot_b[name]
        diff = np.where(np.isfinite(diff), diff, np.nan)  # a rep whose resampled ceiling is zero is left out
        # Every rep can be undefined (e.g. each resample drew only drives whose ceiling is zero): then there is no CI.
        defined = bool(np.isfinite(diff).any())
        out[name] = {
            "a": a,
            "b": b,
            "diff": a - b,
            "ci95": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))] if defined else None,
        }
    return out


def score(
    counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    history: Mapping[str, int],
    pairs: Sequence[tuple[str, str]],
    *,
    gate: str = DEFAULT_GATE,
    ceiling: str = DEFAULT_CEILING,
    reps: int = 2000,
    seed: int = 0,
    floor: Floor = Floor(),
    doppler_gates: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Per-arm and per-pair results, each with the subsets in order ``no_prefix``, ``prefix``, ``all``.

    Arms scored with different Doppler gates are refused (:func:`check_same_doppler_gate`) instead of scored side by
    side. The gate is read from each arm's counts when they come from :func:`load_counts` (:class:`LabelledCounts`), or
    given as ``doppler_gates`` (arm -> gate, which must name every arm, from :func:`load_counts_and_gate`); see
    :func:`arm_doppler_gates`. Hand-built counts that no arm labels are scored as before.

    Every value is returned whatever the sample size; ``floor_ok`` says whether it meets ``floor``
    (:func:`withhold_below_floor` moves every number of a subset that does not, and its raw counters, to the
    appendix; a persistent-point read is checked on its own scans). An arm block also gives the manifest's
    clips in the subset (``manifest_clips``) and how many of them the arm did not score (``missing_clips``): arms with
    different missing clips are not scored on the same clips, so only their paired comparison is like for like.

    A zero ceiling (no real-vs-real match) is an error in a subset that meets the floor; below the floor the subset's
    headline is ``None`` (undefined) and its other numbers are still computed, for the appendix.
    """
    labels = arm_doppler_gates(counts, doppler_gates)
    check_same_doppler_gate(labels)
    # compare() re-checks the label of each side: hand it the validated labels, so plain counts that ``doppler_gates``
    # labelled beside a loaded arm are not refused as "unlabelled" (the motion check below keeps the original counts)
    checked = {
        arm: rows if isinstance(rows, LabelledCounts) or arm not in labels else LabelledCounts(rows, labels[arm])
        for arm, rows in counts.items()
    }
    arms: dict[str, dict] = {}
    for arm, rows in counts.items():
        arms[arm] = {}
        for subset in SUBSETS:
            keys = subset_keys(list(rows), history, subset)
            size = sample_size(rows, keys, gate, floor)
            manifest_clips = len(subset_keys(list(history), history, subset))
            # a zero ceiling is an error only where the number would be a result; below the floor it is an
            # undefined headline in the appendix
            values = point_metrics(rows, keys, gate, ceiling, allow_zero_ceiling=not size["floor_ok"]) if keys else {}
            arms[arm][subset] = {
                **size,
                "manifest_clips": manifest_clips,
                # a record without a scored scan is not a scored clip: it counts as missing (as in sample_size)
                "missing_clips": manifest_clips - size["clips"],
                **values,
            }
            if keys:  # the pooled raw counters the numbers come from (to the appendix with them when withheld)
                arms[arm][subset]["pooled_counts"] = _plain_counts(rows, keys)
            if (persistent := persistent_sample_size(rows, keys, gate, floor)) is not None:
                arms[arm][subset]["persistent_sample_size"] = persistent
    compared: dict[str, dict] = {}
    pair_clips: dict[str, list[str]] = {}
    for a, b in pairs:
        for arm in (a, b):
            if arm not in counts:
                raise KeyError(f"pair {a}:{b}: no counts for arm {arm!r}")
        compared[f"{a}-vs-{b}"] = {}
        for subset in SUBSETS:
            # A pair is matched on the clips both arms scored: a record without a scored scan (all counters zero) is
            # no clip, so it neither pairs with the other arm's scored clip nor adds a drive to the bootstrap.
            keys_a, keys_b = (
                [k for k in subset_keys(list(counts[arm]), history, subset) if counts[arm][k]["all|scans"] > 0]
                for arm in (a, b)
            )
            shared = sorted(set(keys_a) & set(keys_b))
            unequal = [k for k in shared if counts[a][k]["all|scans"] != counts[b][k]["all|scans"]]
            if unequal:
                raise ValueError(
                    f"pair {a}:{b}: {len(unequal)} shared clips have different numbers of scored scans, e.g. {unequal[:2]}"
                    " (a paired comparison needs the same scans in both arms)"
                )
            size_a, size_b = (sample_size(counts[arm], shared, gate, floor) for arm in (a, b))
            # Real points do not depend on the model, so equal scan counts with other real points mean the arms
            # scored other real scans of the clip (e.g. host vs sensor radar time base). Each arm's headline is still
            # F1 / ceiling on its own scans, but the pair is matched by clip, not by scan: report how many differ.
            other_scans = other_real_scan_clips(counts[a], counts[b], shared, gate, ceiling)
            # the pair's clips and drives are its shared scored clips, as each arm's sample_size counts them
            block: dict[str, Any] = {
                "clips": len(shared),
                # scored clips only one arm has
                "clips_only_in_a": len(keys_a) - len(shared),
                "clips_only_in_b": len(keys_b) - len(shared),
                "clips_with_other_real_scans": other_scans,
                "drives": len({drive_of(k) for k in shared}),
                "counts": {"a": size_a, "b": size_b},
                "floor_ok": size_a["floor_ok"] and size_b["floor_ok"],
            }
            persistent = {arm: persistent_sample_size(counts[arm], shared, gate, floor) for arm in (a, b)}
            if all(size is not None for size in persistent.values()):
                block["persistent_counts"] = {"a": persistent[a], "b": persistent[b]}
            if shared:
                block["pooled_counts"] = {"a": _plain_counts(counts[a], shared), "b": _plain_counts(counts[b], shared)}
                block["metrics"] = compare(
                    checked[a], checked[b], shared, gate, reps, seed, ceiling, allow_zero_ceiling=not block["floor_ok"]
                )
                block["verdict"] = verdict(block["metrics"]["headline"]["ci95"])
            compared[f"{a}-vs-{b}"][subset] = block
            if subset == "all":
                pair_clips[f"{a}-vs-{b}"] = shared
    out: dict[str, Any] = {"arms": arms, "pairs": compared}
    # one motion per shared clip: a warning (never a refusal) when the arms' count files name different cache entries
    check = motion_entry_check(counts, pairs, pair_clips, ceiling, arm_doppler_gates(counts, doppler_gates))
    if check is not None:
        out["motion_entry_check"] = check
    return out


def read_cutoff_manifest(path: Path) -> dict[str, Any]:
    """The cut-off record of a re-decode ``MANIFEST.json`` (``mode`` "density" = the density-matched tau*)."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"{path}: a cut-off manifest must be a JSON object, not {type(record).__name__}")
    calibration = record.get("calibration") or {}
    if not isinstance(calibration, dict):
        raise ValueError(f"{path}: its 'calibration' must be a JSON object, not {type(calibration).__name__}")
    return {
        "mode": record.get("mode"),
        "tau": record.get("tau"),
        "rule": record.get("cutoff_rule"),
        "calibration_set": calibration.get("desc"),
        "calibration_clips": calibration.get("clips"),
        "edge": calibration.get("density_edge"),
    }


def cutoff_of(dump_dir: Path) -> dict[str, Any] | None:
    """The cut-off record of a dump directory's ``MANIFEST.json`` (a calibrated re-decode), or ``None``."""
    manifest = Path(dump_dir) / "MANIFEST.json"
    return read_cutoff_manifest(manifest) if manifest.exists() else None


def cutoff_problem(cutoff: Mapping[str, Any] | None) -> str | None:
    """Why ``cutoff`` is not a calibrated density-matched cut-off (``None`` when it is)."""
    if cutoff is None:
        return "no cut-off recorded (no --cutoff-manifest and no 'cutoff' in the count files)"
    if not isinstance(cutoff, Mapping):
        return f"the cut-off record is not a mapping with 'mode' and 'tau' ({cutoff!r})"
    tau = cutoff.get("tau")
    if cutoff.get("mode") != "density":
        return f"cut-off mode {cutoff.get('mode')!r} (tau {tau!r}) is not the density-matched tau*"
    if not (isinstance(tau, int | float) and not isinstance(tau, bool) and np.isfinite(tau)):
        return f"the density-matched cut-off records no finite value ({tau!r})"
    if not 0 < tau < 1:
        return (
            f"the density-matched cut-off {tau!r} is not a probability cut-off (it must lie strictly between 0 and 1)"
        )
    return None


# The cut-off grid of the radar team's calibration (the sweep's grid too: 0.05 to 0.95 in steps of 0.025). A tau* at
# its end is clamped there, not a true density match (the model generates too many or too few points even at the end).
CUTOFF_GRID_BOUNDS = (0.05, 0.95)


def cutoff_edge(cutoff: Mapping[str, Any] | None, grid: tuple[float, float] = CUTOFF_GRID_BOUNDS) -> str | None:
    """Why a density-matched cut-off is clamped at the end of the cut-off grid (``None`` when it is not): the edge
    the record states, else a tau at a bound of ``grid`` (the calibration's grid by default; the sweep passes the
    grid of its own count files)."""
    if not isinstance(cutoff, Mapping) or cutoff.get("mode") != "density":
        return None
    if cutoff.get("edge"):
        return str(cutoff["edge"])
    tau = cutoff.get("tau")
    if not isinstance(tau, int | float) or isinstance(tau, bool):
        return None
    if np.isclose(tau, grid[1]):
        return "clamped at the top of the cut-off grid: not a true density match"
    if np.isclose(tau, grid[0]):
        return "clamped at the bottom of the cut-off grid: not a true density match"
    return None


def count_files_cutoff(directory: Path) -> dict[str, Any] | None:
    """The ``cutoff`` the count files under ``directory`` record (written by ``dit_headline_counts``), or ``None``
    when none records one. Files that disagree, or a mix of files with and without one, are an error."""
    values = []
    for path in sorted(Path(directory).rglob("*.json")):
        data = json.loads(path.read_text())
        values.append(json.dumps(data["cutoff"], sort_keys=True) if "cutoff" in data else None)
    recorded = set(values)
    if recorded == {None} or not recorded:
        return None
    if len(recorded) > 1:
        raise ValueError(f"the count files under {directory} record different cut-offs: {sorted(map(str, recorded))}")
    return json.loads(next(iter(recorded)))


APPENDIX = "appendix_below_floor"
PERSISTENT_BELOW_FLOOR = "persistent-point read below the display floor"
APPENDIX_LABEL = "Appendix: not a result (below the display floor, or not at a calibrated cut-off)"
SIZE_FIELDS = ("clips", "drives", "scans", "real_points")


def _plain_counts(rows: Mapping[str, Mapping[str, float]], keys: Sequence[str]) -> dict[str, float]:
    return {name: float(value) for name, value in pooled(rows, keys).items()}


def withhold_below_floor(
    result: Mapping[str, Any], not_calibrated: Mapping[str, Mapping[str, str]] | None = None
) -> dict[str, Any]:
    """A copy of a :func:`score` result with every Strict F1 number of a subset below the display floor moved to the
    appendix.

    The floor is a display rule for the whole Strict F1 family: a subset below it is never a headline, a main-table
    number or a leaderboard value, but it is not dropped either. In the main blocks, such an arm subset gets ``None``
    for every metric (``headline``, ``f1``, ``ceiling``, ``precision``, ``recall`` and the secondary persistent-point
    reads); such a pair subset gets ``None`` for both values, the difference and the CI of every metric, and for the
    verdict. Sample sizes, coverage and ``floor_ok`` stay. The withheld numbers go to the top-level
    ``appendix_below_floor`` section, ``{"arms": {arm: {subset: entry}}, "pairs": {pair: {subset: entry}}}``, each
    entry with its sample sizes, ``floor_ok`` and the ``reason``.

    ``not_calibrated`` (``{"arms": {arm: reason}, "pairs": {pair: reason}}``) names the arms (and the pairs involving
    them) whose points were not scored at a calibrated density-matched cut-off: every subset of those goes to the
    appendix the same way, whatever its size, labelled ``"not at a calibrated cut-off: <reason>"``.
    """
    out = copy.deepcopy(dict(result))
    appendix: dict[str, dict[str, dict[str, Any]]] = {"arms": {}, "pairs": {}}
    uncalibrated = not_calibrated or {"arms": {}, "pairs": {}}

    def reason(floor_ok: bool, cutoff_problem: str | None) -> str:
        reasons = [] if floor_ok else ["below the display floor"]
        if cutoff_problem is not None:
            reasons.append(f"not at a calibrated cut-off: {cutoff_problem}")
        return "; ".join(reasons)

    def persistent_counters(pooled_counts: dict[str, float]) -> dict[str, float]:
        """The persistent read's counters, removed from ``pooled_counts``."""
        names = [name for name in pooled_counts if "_pers_" in name]
        return {name: pooled_counts.pop(name) for name in names}

    persistent_reason = PERSISTENT_BELOW_FLOOR
    for arm, subsets in out["arms"].items():
        problem = uncalibrated["arms"].get(arm)
        for subset, block in subsets.items():
            family = [name for name in (*METRICS, *SECONDARY_METRICS) if name in block]
            secondary = [name for name in SECONDARY_METRICS if name in block]
            persistent = block.get("persistent_sample_size")
            if block["floor_ok"] and problem is None and secondary and persistent and not persistent["floor_ok"]:
                # the headline is a result, its persistent-point read (fewer scans) is not: only the read moves
                appendix["arms"].setdefault(arm, {})[subset] = {
                    **{name: block[name] for name in SIZE_FIELDS},
                    "floor_ok": True,
                    "reason": persistent_reason,
                    "persistent_sample_size": persistent,
                    **{name: block[name] for name in secondary},
                    "pooled_counts": persistent_counters(block.get("pooled_counts") or {}),
                }
                block.update(dict.fromkeys(secondary))
                continue
            if (block["floor_ok"] and problem is None) or not family:
                continue
            appendix["arms"].setdefault(arm, {})[subset] = {
                **{name: block[name] for name in SIZE_FIELDS},
                "floor_ok": block["floor_ok"],
                "reason": reason(block["floor_ok"], problem),
                **{name: block[name] for name in family},
                # the persistent-point read moves too: its own sample goes with it, as on the persistent-only path
                **({"persistent_sample_size": persistent} if secondary and persistent else {}),
                **({"pooled_counts": block.pop("pooled_counts")} if "pooled_counts" in block else {}),
            }
            block.update(dict.fromkeys(family))
    for pair, subsets in out["pairs"].items():
        problem = uncalibrated["pairs"].get(pair)
        for subset, block in subsets.items():
            persistent = block.get("persistent_counts") or {}
            secondary = [name for name in SECONDARY_METRICS if name in (block.get("metrics") or {})]
            if (
                block["floor_ok"]
                and problem is None
                and secondary
                and persistent
                and not all(size["floor_ok"] for size in persistent.values())
            ):
                pooled_counts = block.get("pooled_counts") or {"a": {}, "b": {}}
                appendix["pairs"].setdefault(pair, {})[subset] = {
                    "clips": block["clips"],
                    "drives": block["drives"],
                    "clips_only_in_a": block.get("clips_only_in_a", 0),
                    "clips_only_in_b": block.get("clips_only_in_b", 0),
                    "counts": block["counts"],
                    "persistent_counts": persistent,
                    "floor_ok": True,
                    "reason": persistent_reason,
                    "metrics": {name: block["metrics"][name] for name in secondary},
                    "pooled_counts": {side: persistent_counters(pooled_counts[side]) for side in ("a", "b")},
                }
                block["metrics"].update({name: dict.fromkeys(("a", "b", "diff", "ci95")) for name in secondary})
                continue
            if (block["floor_ok"] and problem is None) or "metrics" not in block:
                continue
            appendix["pairs"].setdefault(pair, {})[subset] = {
                "clips": block["clips"],
                "drives": block["drives"],
                "clips_only_in_a": block.get("clips_only_in_a", 0),
                "clips_only_in_b": block.get("clips_only_in_b", 0),
                "counts": block["counts"],
                "floor_ok": block["floor_ok"],
                "reason": reason(block["floor_ok"], problem),
                "metrics": block["metrics"],
                "verdict": block["verdict"],
                **({"persistent_counts": persistent} if secondary and persistent else {}),
                **({"pooled_counts": block.pop("pooled_counts")} if "pooled_counts" in block else {}),
            }
            block["metrics"] = {name: dict.fromkeys(("a", "b", "diff", "ci95")) for name in block["metrics"]}
            block["verdict"] = None
    out[APPENDIX] = appendix
    return out


def _number(value: float | None, width: int = 8) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{value:{width}.4f}"


def _size_text(n: Mapping[str, Any]) -> str:
    return f"{n['clips']} clips, {n['drives']} drives, {n['scans']} scans, {n['real_points']} real pts"


def format_appendix(appendix: Mapping[str, Any]) -> list[str]:
    """The appendix section of the table: every withheld number, with its sample size, under a clear label."""
    if not appendix["arms"] and not appendix["pairs"]:
        return []
    lines = ["", APPENDIX_LABEL]
    lines.append(
        f"{'arm':<36} {'subset':<20} {'clips':>5} {'drives':>6} {'scans':>6} {'real pts':>9}  "
        f"{'headline':>8}  {'F1':>8}  {'ceiling':>8}  {'prec':>8}  {'recall':>8}"
    )
    for arm, subsets in appendix["arms"].items():
        for subset, e in subsets.items():
            # a persistent-only entry has no headline numbers of its own: "-" (they are results, in the main table)
            values = "  ".join(_number(e[name]) if name in e else f"{'-':>8}" for name in METRICS)
            secondary = [name for name in SECONDARY_METRICS if name in e]
            # a persistent-only entry shows the read's own sample (its clips, drives, scans, persistent points)
            n = e["persistent_sample_size"] if e.get("reason") == PERSISTENT_BELOW_FLOOR else e
            lines.append(
                f"{arm:<36} {SUBSET_LABELS[subset]:<20} {n['clips']:>5} {n['drives']:>6} {n['scans']:>6} "
                f"{n['real_points']:>9}  {values}"
                + (f"  [{e['reason']}]" if e.get("reason") else "")
                + (
                    "  persistent: " + ", ".join(f"{name} {_number(e[name], 0).strip()}" for name in secondary)
                    if secondary
                    else ""
                )
                # a whole withheld block shows the persistent read's own sample next to the headline's
                + (
                    f"  (persistent read: {_size_text(e['persistent_sample_size'])})"
                    if "persistent_sample_size" in e and e.get("reason") != PERSISTENT_BELOW_FLOOR
                    else ""
                )
                + _edge_note(e)
            )
    for pair, subsets in appendix["pairs"].items():
        for subset, e in subsets.items():
            m = e["metrics"].get("headline")
            if m is None:
                text = "persistent-point read only"
            elif m["a"] is None or m["b"] is None:
                text = "headline undefined"
            else:
                ci = "n/a" if m["ci95"] is None else f"[{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]"
                text = f"headline {m['b']:.4f} -> {m['a']:.4f}  {m['diff']:+.4f} {ci}  {e['verdict'] or 'n/a'}"
            per_side = e["persistent_counts"] if e.get("reason") == PERSISTENT_BELOW_FLOOR else e["counts"]
            sizes = "; ".join(f"{side.upper()}: {_size_text(n)}" for side, n in per_side.items())
            if "persistent_counts" in e and e.get("reason") != PERSISTENT_BELOW_FLOOR:
                persistent_sizes = "; ".join(
                    f"{side.upper()}: {_size_text(n)}" for side, n in e["persistent_counts"].items()
                )
                sizes += f"; persistent read: {persistent_sizes}"
            lines.append(
                f"{pair:<36} {SUBSET_LABELS[subset]:<20} {e['clips']:>5} {e['drives']:>6}  {text}  ({sizes})"
                + (f"  [{e['reason']}]" if e.get("reason") else "")
                + pairing_note(e)
                + _edge_note(e)
            )
    return lines


def format_table(result: Mapping[str, Any]) -> str:
    """Plain-text tables: one line per arm and subset, then one per pair and subset (primary subset first), then the
    appendix of numbers below the display floor (:func:`withhold_below_floor`), if any.

    In the main tables a number moved to the appendix (below the floor, or not at a calibrated cut-off) reads
    "appendix"; an undefined one reads "n/a". The table starts with the cut-off each arm was read at, when known.
    """
    moved = result.get(APPENDIX) or {"arms": {}, "pairs": {}}
    lines = []
    meta = result.get("meta", {})
    if meta.get(GATE_METRIC_FIELD) is not None:
        # The gate is part of the metric's identity: a copied table must say which Strict F1 it is.
        lines.append(f"Strict F1 gate: {meta[GATE_METRIC_FIELD]} (prefix {meta['gate']})")
    if meta.get(DOPPLER_GATE_VELOCITY_FIELD) is not None:
        # Part of the metric's identity too: the Doppler tolerance read the radar's own velocity ("sensor") or the ego
        # speed ("ego_speed"), and the two are not comparable.
        lines.append(f"Doppler gate velocity: {meta[DOPPLER_GATE_VELOCITY_FIELD]}")
    for arm, info in (meta.get("cutoffs") or {}).items():
        lines.append(f"cut-off of {arm}: {info['label']}")
    # one motion per shared clip (sensor mode): a loud warning when the compared arms' count files name different entries
    warnings = format_motion_entry_warnings(result.get("motion_entry_check"))
    lines.extend(warnings)
    if lines:
        lines.append("")
    lines.append(f"{'arm':<36} {'subset':<20} {'clips':>5}  {'headline':>8}  {'F1':>8}  {'ceiling':>8}  floor")
    for arm, subsets in result["arms"].items():
        for subset, block in subsets.items():
            if "headline" not in block:
                lines.append(f"{arm:<36} {SUBSET_LABELS[subset]:<20} {block['clips']:>5}  (no clips)")
                continue
            withheld = "appendix" if subset in moved["arms"].get(arm, {}) else "n/a"
            headline, f1_text, ceiling = (
                f"{withheld:>8}" if block[name] is None else f"{block[name]:8.4f}"
                for name in ("headline", "f1", "ceiling")
            )
            missing = block.get("missing_clips", 0)
            lines.append(
                f"{arm:<36} {SUBSET_LABELS[subset]:<20} {block['clips']:>5}  {headline}  "
                f"{f1_text}  {ceiling}  {'ok' if block['floor_ok'] else 'BELOW FLOOR'}"
                + (f"  (missing {missing} of {block['manifest_clips']} manifest clips)" if missing else "")
                + _edge_note(block)
            )
    secondary = [
        (arm, subset, block)
        for arm, subsets in result["arms"].items()
        for subset, block in subsets.items()
        if "persistent_recall" in block
    ]
    if secondary:
        lines.append("")
        lines.append(
            f"{'secondary: persistent points':<36} {'subset':<20} {'clips':>5}  {'recall/c':>8}  {'F1dc/c':>8}  {'share':>8}"
        )
        for arm, subset, block in secondary:
            missing_text = "appendix" if subset in moved["arms"].get(arm, {}) else "n/a"
            values = "  ".join(
                f"{missing_text:>8}" if block[name] is None else f"{block[name]:8.4f}" for name in SECONDARY_METRICS
            )
            # the read's own clips (those holding persistent real points), not the headline's
            n = (block.get("persistent_sample_size") or {}).get("clips", block["clips"])
            lines.append(f"{arm:<36} {SUBSET_LABELS[subset]:<20} {n:>5}  {values}")
    appendix = format_appendix(result[APPENDIX]) if APPENDIX in result else []
    if not result["pairs"]:
        return "\n".join([*lines, *appendix])
    lines.append("")
    lines.append(f"{'pair':<36} {'subset':<20} {'clips':>5}  {'B':>8} -> {'A':>8}  {'A - B':>9}  {'95% CI':<22} floor")
    for key, subsets in result["pairs"].items():
        for subset, block in subsets.items():
            m = (block.get("metrics") or {}).get("headline")
            if m is None:
                lines.append(
                    f"{key:<36} {SUBSET_LABELS[subset]:<20} {block['clips']:>5}  (no shared clips)"
                    + pairing_note(block)
                )
                continue
            if m["a"] is None or m["b"] is None:
                entry = moved["pairs"].get(key, {}).get(subset)
                why = "headline undefined" if entry is None else f"{entry['reason']}: see the appendix"
                lines.append(
                    f"{key:<36} {SUBSET_LABELS[subset]:<20} {block['clips']:>5}  ({why})" + pairing_note(block)
                )
                continue
            ci = "n/a" if m["ci95"] is None else f"[{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]"
            other = block.get("clips_with_other_real_scans", 0)
            lines.append(
                f"{key:<36} {SUBSET_LABELS[subset]:<20} {block['clips']:>5}  {m['b']:8.4f} -> {m['a']:8.4f}  "
                f"{m['diff']:+9.4f}  {ci:<22} {'ok' if block['floor_ok'] else 'BELOW FLOOR'}"
                + (f"  (other real scans on {other} clips)" if other else "")
                + pairing_note(block)
                + _edge_note(block)
            )
    return "\n".join([*lines, *appendix])


def pairing_note(block: Mapping[str, Any]) -> str:
    """A note for a pair block whose arms did not score the same clips (empty when they did): the pair is computed on
    the shared scored clips only, so it must not be read as covering every clip of either arm."""
    only_a, only_b = block.get("clips_only_in_a", 0), block.get("clips_only_in_b", 0)
    if not (only_a or only_b):
        return ""
    return f"  (paired on {block['clips']} shared scored clips; {only_a} only in A, {only_b} only in B)"


def label_cutoff_edges(
    result: dict[str, Any], edges: Mapping[str, str | None], pairs: Sequence[tuple[str, str]]
) -> None:
    """Put each arm's grid-edge label (:func:`cutoff_edge`) on every block that holds its numbers: its arm blocks and
    the pair blocks it is in, in the main blocks and the appendix, so the qualification travels with the numbers."""
    sections = (result, result.get(APPENDIX) or {"arms": {}, "pairs": {}})
    for arm, edge in edges.items():
        if edge is None:
            continue
        for section in sections:
            for block in (section["arms"].get(arm) or {}).values():
                block["cutoff_edge"] = edge
    for a, b in pairs:
        labels = {arm: edges[arm] for arm in (a, b) if edges.get(arm)}
        if not labels:
            continue
        for section in sections:
            for block in (section["pairs"].get(f"{a}-vs-{b}") or {}).values():
                block["cutoff_edge"] = labels


def _edge_note(block: Mapping[str, Any]) -> str:
    edge = block.get("cutoff_edge")
    if not edge:
        return ""
    arms = ", ".join(edge) if isinstance(edge, Mapping) else ""
    return f"  (cut-off at the grid edge{': ' + arms if arms else ''}; not a true density match)"


def _finite_or_null(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _finite_or_null(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_or_null(item) for item in value]
    return value


def arm_cutoffs(counts: Sequence[tuple[str, Path]], manifests: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """Per arm: the cut-off its points were scored at (from ``--cutoff-manifest``, else from the count files), where
    it came from, and why it is not a calibrated density-matched cut-off (``problem``, ``None`` when it is)."""
    out: dict[str, dict[str, Any]] = {}
    for arm, directory in counts:
        in_files = count_files_cutoff(directory)
        if arm in manifests:
            cutoff, source = read_cutoff_manifest(manifests[arm]), f"manifest {manifests[arm]}"
            recorded = (in_files.get("mode"), in_files.get("tau")) if isinstance(in_files, Mapping) else in_files
            if in_files is not None and recorded != (cutoff["mode"], cutoff["tau"]):
                raise ValueError(f"{arm}: the count files record cut-off {in_files}, the manifest {cutoff}")
        else:
            cutoff, source = in_files, "count files" if in_files is not None else "none"
        problem = cutoff_problem(cutoff)
        edge = cutoff_edge(cutoff)
        label = (
            (
                f"{cutoff.get('mode')} tau={cutoff.get('tau')} ({source})"
                if isinstance(cutoff, Mapping)
                else "unknown (none recorded)"
                if cutoff is None
                else f"malformed record ({source})"
            )
            + ("" if edge is None else f"; {edge}")
            + ("" if problem is None else " - not a result: in the appendix")
        )
        # (a non-finite tau is written as null: the JSON has no NaN)
        out[arm] = {
            "cutoff": _finite_or_null(cutoff),
            "source": source,
            "problem": problem,
            "edge": edge,
            "label": label,
        }
    return out


def _labelled_path(text: str) -> tuple[str, Path]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError(f"expected ARM=PATH, got {text!r}")
    return label, Path(path)


def _labelled_dir(text: str) -> tuple[str, Path]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError(f"expected ARM=DIR, got {text!r}")
    return label, Path(path)


def _pair(text: str) -> tuple[str, str]:
    a, sep, b = text.partition(":")
    if not sep or not a or not b:
        raise argparse.ArgumentTypeError(f"expected ARM:CONTROL, got {text!r}")
    return a, b


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="fixed-clip manifest JSON (entries with key and history)"
    )
    parser.add_argument(
        "--counts",
        type=_labelled_dir,
        action="append",
        required=True,
        metavar="ARM=DIR",
        help="per-clip count files of one arm (repeat per arm)",
    )
    parser.add_argument(
        "--pair",
        type=_pair,
        action="append",
        default=[],
        metavar="ARM:CONTROL",
        help="paired comparison, reported as ARM - CONTROL (repeatable)",
    )
    parser.add_argument(
        "--gate",
        default=DEFAULT_GATE,
        help="counter prefix of the match gate (default: v = sn_snrrange_sd, gate v2, official; "
        "s = sn_osnr_sd, gate v1, reproduces the numbers published under it)",
    )
    parser.add_argument(
        "--ceiling",
        choices=CEILING_DEFINITIONS,
        default=DEFAULT_CEILING,
        help="ceiling definition (default: ceiling_v2; ceiling_v1 reproduces the numbers published before 2026-11-05)",
    )
    parser.add_argument("--history-field", default=HISTORY_FIELD, help="manifest field: clean history latents per clip")
    parser.add_argument("--reps", type=int, default=2000, help="bootstrap repetitions")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    add_floor_arguments(parser)
    parser.add_argument(
        "--fail-below-floor",
        action="store_true",
        help="exit 2 if any arm or pair subset (or its persistent-point read) is not a result: below the floor, or "
        "not at a calibrated cut-off",
    )
    parser.add_argument(
        "--show-below-floor",
        action="store_true",
        help="no effect, kept so older command lines still run: numbers below the floor are always in the appendix",
    )
    parser.add_argument(
        "--cutoff-manifest",
        type=_labelled_path,
        action="append",
        default=[],
        metavar="ARM=MANIFEST.json",
        help="the MANIFEST.json of the re-decode an arm's counts were made from (its cut-off); without it, the cut-off "
        "the count files record. An arm not at the density-matched tau* is not a result (appendix)",
    )
    parser.add_argument("--out", type=Path, help="write the full result as JSON")
    args = parser.parse_args(argv)

    labels = [label for label, _ in args.counts]
    if len(set(labels)) != len(labels):
        parser.error(f"an arm is given twice in --counts: {labels}")
    floor = floor_from_args(parser, args)
    if args.show_below_floor:
        print(
            "note: --show-below-floor has no effect; numbers below the display floor are always listed in the appendix",
            file=sys.stderr,
        )
    history = load_history(args.manifest, args.history_field)
    # every arm must be scored with the same gate definition, or the headlines (and their pairs) are not comparable;
    # each arm's gate comes from the same read as its counts
    try:
        loaded = {label: load_counts_and_gate(path, args.gate, args.ceiling) for label, path in args.counts}
        arm_gates = {label: arm_gate for label, (_, arm_gate) in loaded.items()}
        check_same_doppler_gate(arm_gates)
    except MixedDopplerGateError as error:
        parser.error(str(error))
    counts = {label: rows for label, (rows, _) in loaded.items()}
    result = score(
        counts,
        history,
        args.pair,
        gate=args.gate,
        ceiling=args.ceiling,
        reps=args.reps,
        seed=args.seed,
        floor=floor,
        doppler_gates=arm_gates,
    )
    manifest_arms = [arm for arm, _ in args.cutoff_manifest]
    if len(set(manifest_arms)) != len(manifest_arms):
        parser.error(f"an arm is given twice in --cutoff-manifest: {manifest_arms}")
    cutoffs = arm_cutoffs(args.counts, dict(args.cutoff_manifest))
    unknown = sorted(set(dict(args.cutoff_manifest)) - set(labels))
    if unknown:
        parser.error(f"--cutoff-manifest for arms without --counts: {unknown}")
    arm_problems = {arm: info["problem"] for arm, info in cutoffs.items() if info["problem"] is not None}
    pair_problems = {
        f"{a}-vs-{b}": "; ".join(f"{arm}: {arm_problems[arm]}" for arm in (a, b) if arm in arm_problems)
        for a, b in args.pair
        if a in arm_problems or b in arm_problems
    }
    result = withhold_below_floor(result, {"arms": arm_problems, "pairs": pair_problems})
    label_cutoff_edges(result, {arm: info["edge"] for arm, info in cutoffs.items()}, args.pair)
    result = {
        "meta": {
            "primary_subset": PRIMARY_SUBSET,
            "subsets": {name: SUBSET_LABELS[name] for name in SUBSETS},
            "subset_rule": f"no_prefix: {args.history_field} == 0; prefix: {args.history_field} >= 1; all: every clip",
            "gate": args.gate,
            GATE_METRIC_FIELD: GATE_METRICS.get(args.gate),
            "ceiling": args.ceiling,
            DOPPLER_GATE_VELOCITY_FIELD: next(iter(arm_gates.values())),
            "bootstrap": {"reps": args.reps, "seed": args.seed, "cluster": "drive (clip key up to the first '_')"},
            "floor": asdict(floor),
            "below_floor": f"never in the main blocks; listed under {APPENDIX} (not a result)",
            # the cut-off each arm's points were scored at; an arm not at the density-matched tau* is not a result
            "cutoffs": cutoffs,
            "manifest": {"path": str(args.manifest), "sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()},
            "counts": {label: str(path) for label, path in args.counts},
        },
        **result,
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(format_table(result))
    below = [f"{k} {s}" for k, v in result["pairs"].items() for s, b in v.items() if not b["floor_ok"]]
    below += [f"{arm} {s}" for arm, v in result["arms"].items() for s, b in v.items() if not b["floor_ok"]]
    if below:
        print("below the display floor:", ", ".join(below))
    if arm_problems:
        print("not at a calibrated cut-off:", ", ".join(sorted(arm_problems)))
    # a persistent-point read withheld on its own floor (its headline a result) is not a result either
    persistent_below = [
        f"{name} {subset}"
        for section in ("arms", "pairs")
        for name, subsets in result[APPENDIX][section].items()
        for subset, entry in subsets.items()
        if entry.get("reason") == PERSISTENT_BELOW_FLOOR
    ]
    if persistent_below:
        print("persistent-point read below the display floor:", ", ".join(persistent_below))
    return 2 if (below or arm_problems or persistent_below) and args.fail_below_floor else 0


if __name__ == "__main__":
    raise SystemExit(main())

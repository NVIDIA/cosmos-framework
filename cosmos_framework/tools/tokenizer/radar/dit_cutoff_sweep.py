# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Diagnostic: the F1-optimal cut-off of the camera-to-radar world model, for moving, stationary and all points.

The model outputs, per radar cell, a probability that the cell holds a point; a **cut-off** (threshold) on it turns the
output into a point cloud. The headline (:mod:`dit_headline_kpi`) uses one cut-off per model, the *density-matched*
one: where the model generates as many points as the real radar on a separate calibration set. This tool sweeps the
cut-off over a grid and reports, for each point set, the **maximum Strict F1** over the sweep, the cut-off where it
occurs and the generated / real point ratio there, next to the average precision (AP) and the density-matched point.
It shows whether points on moving objects and stationary points would want different cut-offs. It is a diagnostic
only: one cut-off is used at inference, and the headline stays the density-matched number.

Point sets (the moving-object method of the radar team's mover KPI): generated points are matched one-to-one to *all*
real points with the official gate; afterwards each point is labelled **moving** if it lies inside the footprint of a
ground-truth object box marked as moving, and **stationary** otherwise. Per set,
``F1 = (matched real points + matched generated points) / (real points + generated points)`` of that set; for all
points this is the usual ``2 TP / (generated + real)``.

Every number is given for the clip subsets of :mod:`dit_headline_kpi` (no radar history first, then with radar
history, then all clips). Per arm, the gap between the moving and stationary F1-optimal cut-offs gets a 95% drive
bootstrap CI. Per pair, the differences of max F1, AP and the density-matched F1 get paired drive-bootstrap CIs (each
rep re-runs the sweep on the resampled counts, so the max may move to another cut-off). A point set below the sample
floor is marked ``indicative`` instead of ``decision-grade``; the moving set usually is (a few % of real points). The
command line never shows an indicative number as a result: its numbers (max F1, cut-off, ratio, precision and recall
at the max, AP, density-matched F1 and ratio, curves; the cut-off gap; for a pair every difference, CI and verdict;
the density-matched headline when the overall set is indicative) are ``null`` in the main blocks and listed in a
separate ``appendix_below_floor`` section, with the set's sample size. Decision-grade output is unchanged.

Input: one directory of per-clip count files per arm (format in ``tools/README.md``, "Cut-off sweep count files").

usage:
    python -m cosmos_framework.tools.tokenizer.radar.dit_cutoff_sweep \\
        --manifest FIXED-CLIP-MANIFEST.json --counts V1=/path/v1 --counts NEW=/path/new --pair NEW:V1 \\
        [--reps 2000] [--seed 0] [--out sweep.json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_framework.evaluation.tokenizer.radar import calibration as cal
from cosmos_framework.tools.tokenizer.radar.dit_headline_kpi import (
    APPENDIX,
    APPENDIX_LABEL,
    HISTORY_FIELD,
    SUBSET_LABELS,
    SUBSETS,
    Floor,
    _labelled_dir,
    _pair,
    add_floor_arguments,
    bootstrap_weights,
    cutoff_edge,
    drive_of,
    floor_from_args,
    load_history,
    pairing_note,
    subset_keys,
    verdict,
)

POINT_SETS = cal.POINT_SETS
SCALARS = ("scans", "real_points", "real_points_moving", "ceiling_tp", "ceiling_npred", "ceiling_ngt")
SWEEP = cal.SWEEP_FIELDS
DENSITY = tuple(f"density_{n}" for n in SWEEP)


class Counts:
    """Per-clip counts of one arm as one matrix (clips x fields), so pooling and bootstrap are one matrix product."""

    def __init__(self, rows: Mapping[str, Mapping[str, Any]]) -> None:
        if not rows:
            raise ValueError("no clips")
        first = next(iter(rows.values()))
        self.cutoffs = np.asarray(first["cutoffs"], dtype=np.float64)
        self.density_cutoff = float(first["density_cutoff"])
        # The density-matched cut-off is a decode probability: one outside (0, 1) is no cut-off of these files.
        if not (np.isfinite(self.density_cutoff) and 0 < self.density_cutoff < 1):
            raise ValueError(f"density_cutoff must lie strictly between 0 and 1, got {first['density_cutoff']!r}")
        if self.cutoffs.ndim != 1 or len(self.cutoffs) < 2 or not np.all(np.diff(self.cutoffs) > 0):
            raise ValueError(f"cutoffs must be a strictly increasing list of at least 2 values, got {first['cutoffs']}")
        # Every cut-off of the grid is a decode probability too: an optimum or edge read off a grid outside (0, 1)
        # would be no cut-off at all.
        if not (np.all(np.isfinite(self.cutoffs)) and np.all((self.cutoffs > 0) & (self.cutoffs < 1))):
            raise ValueError(f"every cut-off must lie strictly between 0 and 1, got {first['cutoffs']}")
        n = len(self.cutoffs)
        self.keys = sorted(rows)
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.matrix = np.zeros((len(self.keys), len(SCALARS) + len(DENSITY) + n * len(SWEEP)), dtype=np.float64)
        for i, key in enumerate(self.keys):
            row = rows[key]
            if list(row["cutoffs"]) != list(first["cutoffs"]) or float(row["density_cutoff"]) != self.density_cutoff:
                raise ValueError(f"clip {key}: cutoffs or density_cutoff differ from the other clips of the arm")
            sweep = [np.asarray(row[f"sweep_{name}"], dtype=np.float64) for name in SWEEP]
            if any(s.shape != (n,) for s in sweep):
                raise ValueError(f"clip {key}: every sweep_* list needs one value per cut-off ({n})")
            cal.validate_sweep_counts(
                {
                    **{f: np.asarray(row[f], np.float64) for f in (*SCALARS, *DENSITY)},
                    **{f"sweep_{name}": v for name, v in zip(SWEEP, sweep)},
                },
                f"clip {key}",
            )
            self.matrix[i] = np.concatenate(
                [[float(row[s]) for s in SCALARS], [float(row[d]) for d in DENSITY], *sweep]
            )

    def pooled(self, keys: Sequence[str], weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Counts summed over ``keys``; with ``weights`` (reps x clips), one sum per bootstrap rep (leading axis)."""
        m = self.matrix[[self.index[k] for k in keys]]
        total = m.sum(0) if weights is None else weights @ m
        out: dict[str, np.ndarray] = {}
        j = 0
        for name in (*SCALARS, *DENSITY):
            out[name] = total[..., j]
            j += 1
        n = len(self.cutoffs)
        for name in SWEEP:
            out[f"sweep_{name}"] = total[..., j : j + n]
            j += n
        return out

    def scans(self, key: str) -> float:
        return float(self.matrix[self.index[key], 0])

    def scored(self, keys: Sequence[str]) -> list[str]:
        """The clips of ``keys`` with at least one scored scan: the clips and drives a report shows (as
        ``dit_headline_kpi.sample_size`` counts them); a record without one adds no data."""
        return [k for k in keys if self.scans(k) > 0]

    def keys_with_points(self, keys: Sequence[str], point_set: str) -> list[str]:
        """The clips of ``keys`` that hold real points of ``point_set``: the clips and drives that set's floor counts."""
        i = {n: SCALARS.index(n) for n in ("real_points", "real_points_moving")}
        out = []
        for k in keys:
            row = self.matrix[self.index[k]]
            total, moving = float(row[i["real_points"]]), float(row[i["real_points_moving"]])
            n = {"overall": total, "moving": moving, "stationary": total - moving}[point_set]
            if n > 0:
                out.append(k)
        return out

    def real_scan_counts(self, key: str) -> tuple[float, ...]:
        """The model-independent counts of a clip (its real points and its ceiling's): equal for arms on the same scans."""
        names = ("real_points", "real_points_moving", "ceiling_tp", "ceiling_npred", "ceiling_ngt")
        return tuple(float(self.matrix[self.index[key], SCALARS.index(n)]) for n in names)


def load_sweep_counts(directory: Path) -> Counts:
    """:class:`Counts` from every ``*.json`` under ``directory`` (searched recursively); a clip twice is an error."""
    rows: dict[str, dict] = {}
    for path in sorted(Path(directory).rglob("*.json")):
        data = json.loads(path.read_text())
        key = data.get("key")
        if not isinstance(key, str):
            raise ValueError(f"{path}: no clip 'key'")
        if key in rows:
            raise ValueError(f"{path}: clip {key} appears twice under {directory}")
        missing = [
            n
            for n in ("cutoffs", "density_cutoff", *SCALARS, *DENSITY, *(f"sweep_{s}" for s in SWEEP))
            if n not in data
        ]
        if missing:
            raise ValueError(f"{path}: missing fields {missing}")
        rows[key] = data
    if not rows:
        raise ValueError(f"no count files (*.json) under {directory}")
    return Counts(rows)


def sweep_metrics(c: Mapping[str, np.ndarray], cutoffs: np.ndarray) -> dict[str, dict[str, Any]]:
    """:func:`calibration.operating_point_diagnostic` (kept as this module's name for it)."""
    return cal.operating_point_diagnostic(c, cutoffs)


def _point_estimate(counts: Counts, keys: Sequence[str], *, allow_zero_ceiling: bool = False) -> tuple[dict, dict]:
    """Pooled counts and metrics of ``keys``; inconsistent counts are errors.

    A zero ceiling (no real-vs-real match) makes the density-matched headline undefined: an error, or with
    ``allow_zero_ceiling`` (a subset below the floor, bound for the appendix) a ``None`` headline next to the
    still-defined F1 sweep.
    """
    pooled = counts.pooled(keys)
    cal.validate_sweep_counts(pooled, f"{len(keys)} clips")
    m = sweep_metrics(pooled, counts.cutoffs)
    if not m["overall"]["ceiling"] > 0:
        if not allow_zero_ceiling:
            raise ValueError(
                f"the ceiling is zero over {len(keys)} clips (e.g. {list(keys)[:2]}): the headline is undefined"
            )
        m["overall"]["density_headline"] = None
    return pooled, m


def _overall_below_floor(counts: Counts, keys: Sequence[str], floor: Floor) -> bool:
    """Whether the overall point set of ``keys`` is below the floor (its numbers then go to the appendix)."""
    real = float(counts.pooled(keys)["real_points"])
    return _set_grade(counts, keys, "overall", real, floor) != "decision-grade"


def grade(scans: float, real_points: float, keys: Sequence[str], floor: Floor) -> str:
    """``decision-grade`` when the point set meets every floor, else ``indicative``.

    ``keys`` are the clips that hold real points of the set, so its clip and drive floors count only those.
    """
    drives = len({drive_of(k) for k in keys})
    ok = (
        scans >= floor.scans
        and real_points >= floor.real_points
        and len(keys) >= floor.clips
        and drives >= floor.drives
    )
    return "decision-grade" if ok else "indicative"


def _ci(x: np.ndarray) -> list[float] | None:
    """95% interval of the finite bootstrap reps; ``None`` when no rep defines the value (e.g. a tiny point set)."""
    x = np.where(np.isfinite(x), x, np.nan)
    if np.isnan(x).all():
        return None
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def _ci_text(ci: Sequence[float] | None, digits: int = 4) -> str:
    return "n/a" if ci is None else f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


SCALAR_KEYS = (
    "max_f1",
    "cutoff_at_max",
    "ratio_at_max",
    "precision_at_max",
    "recall_at_max",
    "ap",
    "max_recall",
    "density_f1",
    "density_ratio",
    "density_precision",
    "density_recall",
    "max_minus_density_f1",
)
PAIRED_KEYS = ("max_f1", "ap", "density_f1")


def _set_grade(counts: Counts, keys: Sequence[str], point_set: str, real_points: float, floor: Floor) -> str:
    """:func:`grade` of one point set: its scans, clips and drives are those of the clips that hold its real points."""
    relevant = counts.keys_with_points(keys, point_set)
    return grade(sum(counts.scans(k) for k in relevant), real_points, relevant, floor)


def _set_size(counts: Counts, keys: Sequence[str], point_set: str, real_points: float) -> dict[str, int]:
    """The sample size :func:`_set_grade` checks: clips, drives and scans of the clips holding the set's real points."""
    relevant = counts.keys_with_points(keys, point_set)
    return {
        "clips": len(relevant),
        "drives": len({drive_of(k) for k in relevant}),
        "scans": int(sum(counts.scans(k) for k in relevant)),
        "real_points": int(real_points),
    }


def _plain(pooled: Mapping[str, Any]) -> dict[str, Any]:
    """Pooled counters as JSON: numbers, and lists for the per-cut-off sweep counters."""
    return {name: np.asarray(value).tolist() for name, value in pooled.items()}


def arm_report(counts: Counts, keys: Sequence[str], floor: Floor, reps: int, seed: int) -> dict[str, Any]:
    """One arm on one clip subset: per point set, the operating points, grade and curves; the moving - stationary gap."""
    pooled, m = _point_estimate(counts, keys, allow_zero_ceiling=_overall_below_floor(counts, keys, floor))
    scans = float(pooled["scans"])
    real = {
        "overall": float(pooled["real_points"]),
        "moving": float(pooled["real_points_moving"]),
        "stationary": float(pooled["real_points"] - pooled["real_points_moving"]),
    }
    scored = counts.scored(keys)
    out: dict[str, Any] = {
        "clips": len(scored),
        "drives": len({drive_of(k) for k in scored}),
        "scans": int(scans),
        "density_cutoff": counts.density_cutoff,
        # a tau* at the end of the cut-off grid is clamped there, not a true density match: said, not hidden
        "density_cutoff_edge": cutoff_edge(
            {"mode": "density", "tau": counts.density_cutoff}, grid=(counts.cutoffs[0], counts.cutoffs[-1])
        ),
        "density_headline": None
        if m["overall"]["density_headline"] is None
        else float(m["overall"]["density_headline"]),
        "point_sets": {},
    }
    for point_set in POINT_SETS:
        out["point_sets"][point_set] = {
            "real_points": int(real[point_set]),
            "grade": _set_grade(counts, keys, point_set, real[point_set], floor),
            "sample_size": _set_size(counts, keys, point_set, real[point_set]),
            **{k: float(m[point_set][k]) for k in SCALAR_KEYS},
            "f1_curve": [float(x) for x in m[point_set]["f1_curve"]],
            "ratio_curve": [float(x) for x in m[point_set]["ratio_curve"]],
        }
    out["pooled_counts"] = _plain(pooled)  # the raw counters (to the appendix when any number here is withheld)
    boot = sweep_metrics(counts.pooled(keys, bootstrap_weights(keys, reps, seed)), counts.cutoffs)
    gap = boot["moving"]["cutoff_at_max"] - boot["stationary"]["cutoff_at_max"]
    out["cutoff_gap_moving_minus_stationary"] = {
        "value": float(m["moving"]["cutoff_at_max"] - m["stationary"]["cutoff_at_max"]),
        "ci95": _ci(gap),
        # a difference of two sets' cut-offs: decision-grade only when both sets are
        "grade": "decision-grade"
        if {out["point_sets"][s]["grade"] for s in ("moving", "stationary")} == {"decision-grade"}
        else "indicative",
    }
    return out


def pair_report(a: Counts, b: Counts, keys: Sequence[str], floor: Floor, reps: int, seed: int) -> dict[str, Any]:
    """Paired A - B on shared ``keys``: max F1, AP and density-matched F1 per point set, with drive-bootstrap CIs."""
    weights = bootstrap_weights(keys, reps, seed)
    below = _overall_below_floor(a, keys, floor) or _overall_below_floor(b, keys, floor)
    (pa, ma), (pb, mb) = (_point_estimate(c, keys, allow_zero_ceiling=below) for c in (a, b))
    ba, bb = sweep_metrics(a.pooled(keys, weights), a.cutoffs), sweep_metrics(b.pooled(keys, weights), b.cutoffs)
    scored = a.scored(keys)  # a shared clip has the same scored scans in both arms
    out: dict[str, Any] = {
        "clips": len(scored),
        "drives": len({drive_of(k) for k in scored}),
        "pooled_counts": {"a": _plain(pa), "b": _plain(pb)},
        "point_sets": {},
    }
    for point_set in POINT_SETS:
        real_a, real_b = (
            float(p["real_points"] - p["real_points_moving"])
            if point_set == "stationary"
            else float(p["real_points_moving" if point_set == "moving" else "real_points"])
            for p in (pa, pb)
        )
        grades = {_set_grade(c, keys, point_set, r, floor) for r, c in ((real_a, a), (real_b, b))}
        block: dict[str, Any] = {
            "grade": "decision-grade" if grades == {"decision-grade"} else "indicative",
            "sample_size": {
                "a": _set_size(a, keys, point_set, real_a),
                "b": _set_size(b, keys, point_set, real_b),
            },
            "cutoff_at_max": {"a": float(ma[point_set]["cutoff_at_max"]), "b": float(mb[point_set]["cutoff_at_max"])},
        }
        for k in PAIRED_KEYS:
            block[k] = {
                "a": float(ma[point_set][k]),
                "b": float(mb[point_set][k]),
                "diff": float(ma[point_set][k] - mb[point_set][k]),
                "ci95": _ci(ba[point_set][k] - bb[point_set][k]),
            }
        block["max_f1_verdict"] = verdict(block["max_f1"]["ci95"])
        out["point_sets"][point_set] = block
    return out


def score(
    counts: Mapping[str, Counts],
    history: Mapping[str, int],
    pairs: Sequence[tuple[str, str]],
    *,
    reps: int = 2000,
    seed: int = 0,
    floor: Floor = Floor(),
) -> dict[str, Any]:
    """Per-arm and per-pair sweep diagnostics, subsets in order ``no_prefix``, ``prefix``, ``all``."""
    arms: dict[str, dict] = {}
    for arm, c in counts.items():
        arms[arm] = {"cutoffs": c.cutoffs.tolist()}
        for subset in SUBSETS:
            # scored clips only: a record without a scored scan is no clip and adds no drive to the bootstrap
            keys = c.scored(subset_keys(c.keys, history, subset))
            arms[arm][subset] = arm_report(c, keys, floor, reps, seed) if keys else {"clips": 0}
    compared: dict[str, dict] = {}
    for a, b in pairs:
        for arm in (a, b):
            if arm not in counts:
                raise KeyError(f"pair {a}:{b}: no counts for arm {arm!r}")
        ca, cb = counts[a], counts[b]
        if not np.array_equal(ca.cutoffs, cb.cutoffs):
            raise ValueError(f"pair {a}:{b}: the arms were swept on different cut-off grids")
        compared[f"{a}-vs-{b}"] = {}
        for subset in SUBSETS:
            # paired on the clips both arms scored (an all-zero record in one arm does not pair with a scored clip)
            scored_a, scored_b = (c.scored(subset_keys(c.keys, history, subset)) for c in (ca, cb))
            shared = sorted(set(scored_a) & set(scored_b))
            unequal = [k for k in shared if ca.scans(k) != cb.scans(k)]
            if unequal:
                raise ValueError(
                    f"pair {a}:{b}: {len(unequal)} shared clips have different scored scans, e.g. {unequal[:2]}"
                )
            report = pair_report(ca, cb, shared, floor, reps, seed) if shared else {"clips": 0}
            # scored clips only one arm has: the pair leaves them out, as in dit_headline_kpi
            report["clips_only_in_a"] = len(scored_a) - len(shared)
            report["clips_only_in_b"] = len(scored_b) - len(shared)
            # Same scan count but other real points: the arms scored other real scans of the clip (e.g. host vs sensor
            # radar time base). The pair is then matched by clip, not by scan; reported, as in dit_headline_kpi.
            report["clips_with_other_real_scans"] = sum(
                ca.real_scan_counts(k) != cb.real_scan_counts(k) for k in shared
            )
            compared[f"{a}-vs-{b}"][subset] = report
    return {"arms": arms, "pairs": compared}


ARM_SET_KEYS = (*SCALAR_KEYS, "f1_curve", "ratio_curve")
PAIR_SET_KEYS = ("cutoff_at_max", *PAIRED_KEYS, "max_f1_verdict")


def move_below_floor_to_appendix(result: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a :func:`score` result whose ``indicative`` numbers are ``None`` in the main blocks and listed under
    ``appendix_below_floor`` (``{"arms": {arm: {subset: ...}}, "pairs": {pair: {subset: ...}}}``), each point set with
    its grade, sample size and ``floor_ok: false``. Decision-grade numbers stay where they are.
    """
    out = copy.deepcopy(dict(result))
    appendix: dict[str, dict[str, dict[str, Any]]] = {"arms": {}, "pairs": {}}
    for arm, subsets in out["arms"].items():
        for subset in SUBSETS:
            report = subsets.get(subset) or {}
            sets = report.get("point_sets") or {}
            entry: dict[str, Any] = {}
            if sets and sets["overall"]["grade"] != "decision-grade" and "density_headline" in report:
                # The headline is the overall set's density-matched F1 over its ceiling: the overall set's sample size.
                entry["density_headline"] = {
                    "value": report["density_headline"],
                    "floor_ok": False,
                    "sample_size": sets["overall"]["sample_size"],
                }
                report["density_headline"] = None
            for point_set, block in sets.items():
                if block["grade"] == "decision-grade":
                    continue
                entry.setdefault("point_sets", {})[point_set] = {
                    "grade": block["grade"],
                    "floor_ok": False,
                    "sample_size": block["sample_size"],
                    **{k: block[k] for k in ARM_SET_KEYS},
                }
                block.update(dict.fromkeys(ARM_SET_KEYS))
            gap = report.get("cutoff_gap_moving_minus_stationary")
            if gap is not None and gap["grade"] != "decision-grade":
                entry["cutoff_gap_moving_minus_stationary"] = dict(
                    gap,
                    floor_ok=False,
                    # the gap is a difference of the two sets' cut-offs: both sets' sample sizes
                    sample_size={s: sets[s]["sample_size"] for s in ("moving", "stationary")},
                )
                gap.update(value=None, ci95=None)
            if entry:
                size = {k: report[k] for k in ("clips", "drives", "scans")}
                appendix["arms"].setdefault(arm, {})[subset] = {
                    **size,
                    "density_cutoff": report["density_cutoff"],
                    **entry,
                    # the raw counters the withheld numbers come from leave the main block with them
                    "pooled_counts": report.pop("pooled_counts", None),
                }
    for pair, subsets in out["pairs"].items():
        for subset in SUBSETS:
            report = subsets.get(subset) or {}
            for point_set, block in (report.get("point_sets") or {}).items():
                if block["grade"] == "decision-grade":
                    continue
                entry = (
                    appendix["pairs"]
                    .setdefault(pair, {})
                    .setdefault(
                        subset,
                        {
                            "clips": report["clips"],
                            "drives": report["drives"],
                            "pooled_counts": report.pop("pooled_counts", None),
                            "point_sets": {},
                        },
                    )
                )
                entry["point_sets"][point_set] = {
                    "grade": block["grade"],
                    "floor_ok": False,
                    "sample_size": block["sample_size"],
                    **{k: block[k] for k in PAIR_SET_KEYS},
                }
                block.update(dict.fromkeys(PAIR_SET_KEYS))
    out[APPENDIX] = appendix
    return out


def _set_line(arm: str, subset: str, point_set: str, v: Mapping[str, Any]) -> str:
    return (
        f"{arm:<14} {SUBSET_LABELS[subset]:<20} {point_set:<11} {v['max_f1']:7.4f} {v['cutoff_at_max']:7.3f} "
        f"{v['ratio_at_max']:6.2f}  {v['density_f1']:7.4f} {v['density_ratio']:10.2f} {v['ap']:6.4f}  {v['grade']}"
    )


def _pair_line(key: str, subset: str, point_set: str, v: Mapping[str, Any], other: int) -> str:
    d = v["max_f1"]
    return (
        f"{key:<30} {SUBSET_LABELS[subset]:<20} {point_set:<11} max F1 {d['b']:.4f} -> {d['a']:.4f} "
        f"({d['diff']:+.4f} {_ci_text(d['ci95'])}) {v['grade']}"
        + (f"  (other real scans on {other} clips)" if other else "")
    )


def _size_text(n: Mapping[str, Any]) -> str:
    return f"{n['clips']} clips, {n['drives']} drives, {n['scans']} scans, {n['real_points']} real pts"


def format_table(result: Mapping[str, Any]) -> str:
    """Plain-text table: per arm, subset and point set, the F1-optimal point next to the density-matched point and AP.

    A point set below the floor reads "in the appendix"; its numbers are listed after the main table under
    "Appendix: not a result (below the display floor, or not at a calibrated cut-off)".
    """
    head = f"{'arm':<14} {'subset':<20} {'points':<11} {'max F1':>7} {'cut-off':>7} {'ratio':>6}  {'dens F1':>7} {'dens ratio':>10} {'AP':>6}  grade"
    lines = [head]
    below = "below the display floor: in the appendix"
    for arm, subsets in result["arms"].items():
        edge = next(
            (r.get("density_cutoff_edge") for r in subsets.values() if isinstance(r, dict) and r.get("clips")), None
        )
        if edge:
            lines.insert(0, f"density-matched cut-off of {arm}: {edge}")
    for arm, subsets in result["arms"].items():
        for subset in SUBSETS:
            block = subsets[subset]
            for point_set, v in (block.get("point_sets") or {}).items():
                if v["max_f1"] is None:
                    lines.append(f"{arm:<14} {SUBSET_LABELS[subset]:<20} {point_set:<11} ({below})")
                    continue
                lines.append(_set_line(arm, subset, point_set, v))
            if "cutoff_gap_moving_minus_stationary" in block:
                g = block["cutoff_gap_moving_minus_stationary"]
                text = (
                    f"({below})" if g["value"] is None else f"{g['value']:+.3f} {_ci_text(g['ci95'], 3)} ({g['grade']})"
                )
                lines.append(f"{arm:<14} {SUBSET_LABELS[subset]:<20} cut-off gap, moving - stationary: {text}")
    for key, subsets in result["pairs"].items():
        for subset in SUBSETS:
            other = subsets[subset].get("clips_with_other_real_scans", 0)
            note = pairing_note(subsets[subset])  # beside each row of the pair's subset, in the main table or appendix
            for point_set, v in (subsets[subset].get("point_sets") or {}).items():
                if v["max_f1"] is None:
                    lines.append(f"{key:<30} {SUBSET_LABELS[subset]:<20} {point_set:<11} ({below})" + note)
                    continue
                lines.append(_pair_line(key, subset, point_set, v, other) + note)
    appendix = result.get(APPENDIX) or {"arms": {}, "pairs": {}}
    if appendix["arms"] or appendix["pairs"]:
        lines += ["", APPENDIX_LABEL, head]
        for arm, subsets in appendix["arms"].items():
            for subset, entry in subsets.items():
                for point_set, v in (entry.get("point_sets") or {}).items():
                    lines.append(_set_line(arm, subset, point_set, v) + f"  ({_size_text(v['sample_size'])})")
                if "density_headline" in entry:
                    h = entry["density_headline"]
                    lines.append(
                        f"{arm:<14} {SUBSET_LABELS[subset]:<20} density-matched headline: "
                        f"{'n/a (zero ceiling)' if h['value'] is None else format(h['value'], '.4f')}"
                        f"  ({_size_text(h['sample_size'])})"
                    )
                if "cutoff_gap_moving_minus_stationary" in entry:
                    g = entry["cutoff_gap_moving_minus_stationary"]
                    lines.append(
                        f"{arm:<14} {SUBSET_LABELS[subset]:<20} cut-off gap, moving - stationary: {g['value']:+.3f} "
                        f"{_ci_text(g['ci95'], 3)} ({g['grade']})  (moving: {_size_text(g['sample_size']['moving'])}; "
                        f"stationary: {_size_text(g['sample_size']['stationary'])})"
                    )
        for key, subsets in appendix["pairs"].items():
            for subset, entry in subsets.items():
                other = result["pairs"][key][subset].get("clips_with_other_real_scans", 0)
                note = pairing_note(result["pairs"][key][subset])
                for point_set, v in entry["point_sets"].items():
                    n = v["sample_size"]  # the paired clips of this point set, per arm
                    lines.append(
                        _pair_line(key, subset, point_set, v, other)
                        + f"  (A: {_size_text(n['a'])}; B: {_size_text(n['b'])})"
                        + note
                    )
    return "\n".join(lines)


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
        help="per-clip cut-off sweep count files of one arm (repeat per arm)",
    )
    parser.add_argument(
        "--pair", type=_pair, action="append", default=[], metavar="ARM:CONTROL", help="reported as ARM - CONTROL"
    )
    parser.add_argument("--history-field", default=HISTORY_FIELD, help="manifest field: clean history latents per clip")
    parser.add_argument("--reps", type=int, default=2000, help="bootstrap repetitions")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    add_floor_arguments(parser)
    parser.add_argument("--out", type=Path, help="write the full result as JSON")
    parser.add_argument(
        "--show-below-floor",
        action="store_true",
        help="no effect, kept so older command lines still run: numbers below the floor are always in the appendix",
    )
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
    counts = {label: load_sweep_counts(path) for label, path in args.counts}
    result = score(counts, history, args.pair, reps=args.reps, seed=args.seed, floor=floor)
    # As dit_headline_kpi: a number below the display floor is never a result; it is listed in the appendix.
    result = move_below_floor_to_appendix(result)
    result = {
        "meta": {
            "diagnostic_only": "one cut-off is used at inference; the headline is the density-matched number",
            "point_sets": {
                "moving": "inside a moving ground-truth object box",
                "stationary": "every other point",
                "overall": "all points",
            },
            "subsets": {name: SUBSET_LABELS[name] for name in SUBSETS},
            "bootstrap": {"reps": args.reps, "seed": args.seed, "cluster": "drive (clip key up to the first '_')"},
            "floor": asdict(floor),
            "below_floor": f"indicative numbers are never in the main blocks; listed under {APPENDIX} (not a result)",
            "manifest": {"path": str(args.manifest), "sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()},
            "counts": {label: str(path) for label, path in args.counts},
        },
        **result,
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(format_table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

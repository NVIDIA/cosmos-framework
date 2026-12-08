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

"""The per-clip count files that :mod:`dit_headline_kpi` reads, written from DiT KPI dumps.

One dump (``*_radar_kpi.npz``, the camera-to-radar world model's output on one fixed clip, already thresholded at the
model's cut-off) gives one JSON file with the counters of one Strict F1 gate, by default the official gate v2
(``sn_snrrange_sd``, counter prefix ``G`` = ``v``; ``--gate-metric sn_osnr_sd`` counts gate v1 under prefix ``s``, the
counts every number before gate v2 was published from), summed over the scored scans ``P .. P+11`` (``P`` = the number
of real radar scans the model was given, at least 1):

* ``all|G_dit_tp / _npred / _ngt``: generated scan vs real scan, one-to-one matching (:func:`calibration.match`);
* ``all|G_lag1v2_tp / _npred / _ngt``: ``ceiling_v2``, the previous real scan moved by the radar's planar motion
  (:func:`calibration.clip_motion` from the dump's map control raster, :func:`calibration.ceiling_cloud_v2`) vs the
  real scan, with the same gate (so the ceiling moves with the gate). The ceiling is a property of the real clip, so
  every arm must be scored against one motion per clip.
  The map control raster is not the same for every arm (the plain map column and the track-fit column give different
  fitted velocities and headings for the same clip), so the motion is fitted once per clip and kept in a motion cache
  (``--motion-cache``, :func:`clip_motion_for`): the first dump of a clip writes it, every later dump of the clip reads
  it, whatever its own raster. Fill a new cache from the plain-map arms (as the official one was) and score every other
  arm against it (the RadarBench exporter reads it only). Without a cache the motion is fitted from the dump's own raster;
* ``all|scans`` and the clip ``key``;
* ``gate_metric``: the gate's name (``dit_headline_kpi`` refuses a file counted with another gate than it reads);
* ``cutoff``: the decoder cut-off the dump's generated points were thresholded at, from the ``MANIFEST.json`` of the
  radar team's calibrated re-decode in ``DUMP_DIR`` (``dit_headline_kpi.cutoff_of``; ``mode`` "density" = the density-matched
  tau*), or ``null`` when the directory records none (e.g. dumps written during training, thresholded at the
  tokenizer's default). ``dit_headline_kpi`` reads it: only a density-matched cut-off makes a headline.

The Doppler gate uses the scan's ego speed: sensor time when the dump has a sensor-time ego file, else host time.
:func:`clip_counts` scores one clip from its point clouds; RadarBench calls it on its clips, so both report the same
numbers.

usage: python -m cosmos_framework.tools.tokenizer.radar.dit_headline_counts DUMP_DIR --out OUT_DIR
       [--workers N] [--gate-metric sn_snrrange_sd|sn_osnr_sd] [--motion-cache DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_framework.evaluation.tokenizer.radar import calibration as cal
from cosmos_framework.evaluation.tokenizer.radar import sensor_noise as sn
from cosmos_framework.tools.tokenizer.radar import score_dit_radar as sdr
from cosmos_framework.tools.tokenizer.radar.dit_headline_kpi import (
    CEILING_COUNTERS,
    GATE_METRIC_FIELD,
    GATE_METRICS,
    cutoff_of,
)
from cosmos_framework.tools.tokenizer.radar.dit_sensor_kpis import clip_points

METRIC = sn.OFFICIAL_METRIC  # gate v2
GATE_PREFIXES = {metric: prefix for prefix, metric in GATE_METRICS.items()}  # gate -> dit_headline_kpi counter prefix
GENERATED = "dit"
CEILING = CEILING_COUNTERS[cal.CEILING_V2]
SCORED_SCANS = sdr.SCORED_SCANS


def scored_scans(n_scans: int, history: int) -> list[int] | None:
    """Scans ``P .. P+11`` with ``P = max(history, 1)``, or ``None`` when the clip is too short."""
    first = max(history, 1)
    return list(range(first, first + SCORED_SCANS)) if n_scans - first >= SCORED_SCANS else None


def side_counts(pairs: Sequence[tuple[dict, dict, float]], metric: str = METRIC) -> dict[str, int]:
    """``tp / npred / ngt`` summed over ``(predicted, real, ambiguity)`` scan pairs (real carries ``ego_mps``)."""
    tp = npred = ngt = 0
    for pred, gt, a in pairs:
        t, p, g = cal.match_counts(pred, gt, a, metric)
        tp, npred, ngt = tp + t, npred + p, ngt + g
    return {"tp": tp, "npred": npred, "ngt": ngt}


def clip_counts(
    generated: Sequence[dict],
    real: Sequence[dict],
    ambiguity: Sequence[float],
    ego_mps: Sequence[float],
    ceiling: Mapping[str, Any],
    *,
    key: str,
    metric: str = METRIC,
) -> dict[str, Any]:
    """The count-file row of one clip: generated vs real on its scored scans, plus its ``ceiling_v2`` counts.

    ``generated`` / ``real`` / ``ambiguity`` / ``ego_mps`` are per scored scan (point dicts in the
    ``sensor_noise.points_from_cells`` layout); ``ceiling`` is :func:`ceiling_v2_counts` of the same scans with the same
    ``metric`` (one of :data:`GATE_PREFIXES`, which also names the counters): ``tp`` / ``npred`` / ``ngt`` and ``gate``,
    the gate they were counted with. The ceiling moves with the gate, so one counted with another gate (or that does
    not name its gate) is refused rather than written under this gate's counters.
    """
    if metric not in GATE_PREFIXES:
        raise ValueError(f"no headline counter prefix for the gate {metric!r}; one of {sorted(GATE_PREFIXES)}")
    if ceiling.get("gate") != metric:
        raise ValueError(
            f"clip {key}: the ceiling counts were counted with the gate {ceiling.get('gate')!r}, not {metric!r}"
        )
    gate = GATE_PREFIXES[metric]
    if not (len(generated) == len(real) == len(ambiguity) == len(ego_mps)):
        raise ValueError(f"clip {key}: per-scan inputs differ in length")
    pairs = [
        (g, {**r, "ego_mps": float(v)}, float(a))
        for g, r, a, v in zip(generated, real, ambiguity, ego_mps, strict=True)
    ]
    row: dict[str, Any] = {"key": key, "all|scans": float(len(real))}
    for side, counts in ((GENERATED, side_counts(pairs, metric)), (CEILING, ceiling)):
        for name in ("tp", "npred", "ngt"):
            row[f"all|{gate}_{side}_{name}"] = float(counts[name])
    return row


def dump_ego(sample: dict) -> np.ndarray:
    """The ego speed per scan the gate uses: sensor time when the dump has it, else host time."""
    return np.asarray(sample["ego_sensor"] if sample["ego_sensor"] is not None else sample["ego"], np.float64)


def motion_cache_file(cache_dir: Path, key: str, meta: dict[str, Any]) -> Path:
    """``<cache_dir>/<key>/<id>.json``: the clip's motion, identified by its time base and scan timing.

    The identity is the clip key, the ego file's ``source`` (time base), ``scan_index`` and ``sensor_timestamp_us``:
    what the scan times of the motion depend on. It does not include the control raster, so every arm's dump of the
    same scans shares one entry.
    """
    if not key or key == "." or Path(key).is_absolute() or "/" in key or "\\" in key or ".." in key:
        raise ValueError(
            f"clip key {key!r} cannot name a motion cache directory: empty, absolute, or holds '/', '\\' or '..'"
        )
    ident = json.dumps(
        [key, meta.get("source"), meta.get("scan_index"), meta.get("sensor_timestamp_us")], sort_keys=True
    )
    return cache_dir / key / f"{hashlib.sha256(ident.encode()).hexdigest()[:24]}.json"


def store_motion(path: Path, motion: cal.ClipMotion) -> bool:
    """Write ``motion`` to the cache file ``path`` unless the file exists; whether this call wrote it.

    The file appears atomically (a parallel reader never sees half a file) and the first writer wins: a second writer
    that fitted the clip at the same time leaves the first one's file in place and must read it (:func:`load_motion`),
    so every arm scores against the same motion whatever the scheduling.
    """
    record = {
        "first": motion.first,
        "velocity": {k: [float(x) for x in v] for k, v in motion.velocity.items()},
        "heading": {k: float(v) for k, v in motion.heading.items()},
        "position": {k: [float(x) for x in v] for k, v in motion.position.items()},
        "velocity_fallback": motion.velocity_fallback,
        "heading_flat": motion.heading_flat,
        "interval_source": motion.interval_source,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(record))
    try:
        os.link(tmp, path)  # fails if the file exists, so the first writer wins
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def load_motion(path: Path) -> cal.ClipMotion:
    """The motion that :func:`store_motion` wrote."""
    record = json.loads(path.read_text())

    def by_scan(d: dict[str, Any]) -> dict[int, Any]:
        return {int(k): v for k, v in d.items()}

    return cal.ClipMotion(
        record["first"],
        {k: np.asarray(v) for k, v in by_scan(record["velocity"]).items()},
        by_scan(record["heading"]),
        {k: np.asarray(v) for k, v in by_scan(record["position"]).items()},
        record["velocity_fallback"],
        record["heading_flat"],
        by_scan(record["interval_source"]),
    )


def motion_cache_entry(path: Path, sample: dict, motion_cache: Path) -> Path:
    """The cache file of a dump's clip (it may not exist yet): what :func:`clip_motion_for` reads and may write."""
    side = Path(str(path)[:-4] + ".ego.json")
    meta = json.loads(side.read_text()) if side.exists() and not sample["ego_sidecar_rejected"] else {}
    return motion_cache_file(motion_cache, str(sample["key"]), meta)


def clip_motion_for(
    path: Path, sample: dict, scans: Sequence[int], motion_cache: Path | None = None, require_cached: bool = False
) -> cal.ClipMotion:
    """The radar's planar motion of a dump's clip, over (at least) scans ``scans[0] - 1 .. scans[-1]``.

    Without ``motion_cache`` the motion is fitted to this dump's map control raster. With it, the clip's cached motion
    is used when there is one, whatever this dump's own raster is; else the motion is fitted over the whole clip and
    cached for the next dump of the clip (``require_cached``: a clip with no cached motion is refused instead, so the
    cache is read only). A cached motion that does not cover the scans is refused.
    """
    a, ego = sample["a"], dump_ego(sample)
    # Scan times from the ego file only when the loader accepted it for this dump; else the scan index / 50 ms.
    side = Path(str(path)[:-4] + ".ego.json")
    meta = json.loads(side.read_text()) if side.exists() and not sample["ego_sidecar_rejected"] else {}
    n_scans = int(sample["shape"][0])
    cached = None if motion_cache is None else motion_cache_entry(path, sample, motion_cache)
    if cached is not None and not cached.exists() and require_cached:
        raise FileNotFoundError(f"{path}: no cached motion for clip {sample['key']!r} in {motion_cache} ({cached})")
    if cached is not None and cached.exists():
        motion = load_motion(cached)
        need = range(scans[0] - 1, scans[-1] + 1)
        if motion.first > need[0] or any(
            t not in motion.velocity or t not in motion.heading or t not in motion.position for t in need
        ):
            raise ValueError(f"{cached}: the cached motion does not cover scans {need[0]} .. {need[-1]}")
        return motion
    with np.load(path, allow_pickle=False) as z:
        control = sdr.rows_by_role([str(label) for label in z["labels"]])["control"]
        if len(control) != 1:
            raise ValueError(f"{path}: {len(control)} map control raster rows; ceiling_v2 needs exactly one")
        control_index, control_values = z[f"row{control[0]}_index"], z[f"row{control[0]}_values"]
    dt, source = cal.scan_intervals_s(n_scans, meta.get("sensor_timestamp_us"), meta.get("scan_index"))
    if cached is None:
        return cal.clip_motion(control_index, control_values, a, ego, scans[0] - 1, scans[-1], dt, source)
    motion = cal.clip_motion(control_index, control_values, a, ego, 0, n_scans - 1, dt, source)
    store_motion(cached, motion)
    return load_motion(
        cached
    )  # the first writer's motion, which is this one unless another dump of the clip got there first


def ceiling_v2_counts(
    path: Path,
    sample: dict,
    scans: Sequence[int],
    metric: str = METRIC,
    motion_cache: Path | None = None,
    require_cached: bool = False,
) -> dict[str, Any]:
    """``calibration.ceiling_counts_v2`` of a dump's real scans, with the clip's motion (:func:`clip_motion_for`)."""
    a, ego = sample["a"], dump_ego(sample)
    motion = clip_motion_for(path, sample, scans, motion_cache, require_cached)
    real = {t: clip_points(sample["real"], t, float(a[t])) for t in range(scans[0] - 1, scans[-1] + 1)}
    out = cal.ceiling_counts_v2(real, ego, a, motion, scans, metric)
    return {"tp": out["ceiling_tp"], "npred": out["ceiling_npred"], "ngt": out["ceiling_ngt"], "gate": metric}


def dump_counts(path: Path, metric: str = METRIC, motion_cache: Path | None = None) -> dict[str, Any] | None:
    """The count-file row of one dump, or ``None`` when the scorer would skip it.

    A dump without a measured ego speed per scan (``ego_known`` false: the loader fills zeros) is skipped too: the
    official gate and the ceiling's motion both use the ego speed, so zeros would give wrong counts.
    """
    sample = sdr.load_sample(Path(path))
    if sample is None or not sample["ego_known"] or len(sample["generated"]) != 1:
        return None
    scans = scored_scans(int(sample["shape"][0]), len(sample["cond"]))
    if scans is None:
        return None
    a, ego = sample["a"], dump_ego(sample)
    return clip_counts(
        [clip_points(sample["generated"][0], t, float(a[t])) for t in scans],
        [clip_points(sample["real"], t, float(a[t])) for t in scans],
        [float(a[t]) for t in scans],
        [float(ego[t]) for t in scans],
        ceiling_v2_counts(Path(path), sample, scans, metric, motion_cache),
        key=sample["key"],
        metric=metric,
    )


def _write(job: tuple[Path, Path, dict[str, Any] | None, str, Path | None]) -> str:
    path, out, cutoff, metric, motion_cache = job
    row = dump_counts(path, metric, motion_cache)
    if row is None:
        out.unlink(missing_ok=True)  # a count file from an earlier run must not outlive the dump's new verdict
        return "skipped"
    row["cutoff"] = cutoff
    row[GATE_METRIC_FIELD] = metric
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(row))
    os.replace(tmp, out)
    return "ok"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump_dir", type=Path, help="searched recursively for *_radar_kpi.npz")
    parser.add_argument("--out", type=Path, required=True, help="count files, at the dumps' relative paths")
    parser.add_argument("--workers", type=int, default=1, help="dumps in parallel (~1.5 GiB RAM each)")
    parser.add_argument(
        "--motion-cache",
        type=Path,
        default=None,
        help="one fitted motion per clip, shared by every arm's dump of it (written by the first dump, read by the "
        "rest); without it each dump's ceiling uses the motion fitted to its own map control raster",
    )
    parser.add_argument(
        "--gate-metric",
        choices=sorted(GATE_PREFIXES),
        default=METRIC,
        help=f"Strict F1 gate (default: {METRIC}, gate v2, official; sn_osnr_sd = gate v1, the counts published "
        "before gate v2)",
    )
    args = parser.parse_args(argv)
    if args.motion_cache is not None and args.motion_cache.resolve().is_relative_to(args.out.resolve()):
        parser.error(
            f"--motion-cache {args.motion_cache} must not be inside --out {args.out} (its files are not count files)"
        )
    dumps = sorted(args.dump_dir.rglob("*_radar_kpi.npz"))
    cutoff = cutoff_of(args.dump_dir)
    jobs = [
        (p, args.out / p.relative_to(args.dump_dir).with_suffix(".json"), cutoff, args.gate_metric, args.motion_cache)
        for p in dumps
    ]
    # The headline reads every count file under --out, so one left by a dump that no longer exists would be scored.
    orphans = sorted(set(args.out.rglob("*.json")) - {job[1] for job in jobs}) if args.out.exists() else []
    if orphans:
        parser.error(
            f"{args.out} holds {len(orphans)} count files of dumps that are not under {args.dump_dir} "
            f"(e.g. {orphans[0]}); use an empty --out or remove them"
        )
    if args.workers > 1:
        with Pool(args.workers) as pool:
            status = pool.map(_write, jobs, chunksize=1)
    else:
        status = [_write(job) for job in jobs]
    print(f"{status.count('ok')} count files written to {args.out}; {status.count('skipped')} dumps skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

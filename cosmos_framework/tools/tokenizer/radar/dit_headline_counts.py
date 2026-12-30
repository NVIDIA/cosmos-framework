# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
  arm against it (the RadarBench exporter reads it only). The cache is required with the sensor-velocity gate (the
  default): without one the motion would be fitted from each dump's own raster and identical predictions would score
  differently. With ``--no-sensor-velocity-gate`` it stays optional and a run without one fits each dump's own raster, as
  before. A count file scored with a cache records the cache entry it read (``motion_entry``: id and SHA-256), which
  ``dit_headline_kpi`` compares across arms;
* ``all|scans`` and the clip ``key``;
* ``gate_metric``: the gate's name (``dit_headline_kpi`` refuses a file counted with another gate than it reads);
* ``cutoff``: the decoder cut-off the dump's generated points were thresholded at, from the ``MANIFEST.json`` of the
  radar team's calibrated re-decode in ``DUMP_DIR`` (``dit_headline_kpi.cutoff_of``; ``mode`` "density" = the density-matched
  tau*), or ``null`` when the directory records none (e.g. dumps written during training, thresholded at the
  tokenizer's default). ``dit_headline_kpi`` reads it: only a density-matched cut-off makes a headline.

The Doppler gate's Doppler half-width follows the radar's own velocity at its mount, read per scan from the clip's
motion (the same cached motion the ceiling uses), on the model's side and the ceiling's side alike (the default,
``calibration.SENSOR_VELOCITY_GATE``). Its scalar ego speed (sensor time when the dump has a sensor-time ego file, else
host time) is the fallback speed along the boresight with ``--no-sensor-velocity-gate``, the definition of every number
published up to 2026-11-23. Each count file records which (``doppler_gate_velocity``: ``ego_speed`` / ``sensor``, see
``dit_headline_kpi.doppler_gate_velocity``).
:func:`clip_counts` scores one clip from its point clouds; RadarBench calls it on its clips, so both report the same
numbers.

usage: python -m cosmos_framework.tools.tokenizer.radar.dit_headline_counts DUMP_DIR --out OUT_DIR
       [--workers N] [--gate-metric sn_snrrange_sd|sn_osnr_sd] [--motion-cache DIR] [--no-sensor-velocity-gate]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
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
    velocity: Sequence[Sequence[float] | np.ndarray | None] | np.ndarray | None = None,
    sensor_velocity_gate: bool | None = None,
) -> dict[str, Any]:
    """The count-file row of one clip: generated vs real on its scored scans, plus its ``ceiling_v2`` counts.

    ``generated`` / ``real`` / ``ambiguity`` / ``ego_mps`` are per scored scan (point dicts in the
    ``sensor_noise.points_from_cells`` layout); ``ceiling`` is :func:`ceiling_v2_counts` of the same scans, with the same
    ``metric`` (one of :data:`GATE_PREFIXES`, which also names the counters) and ``sensor_velocity_gate`` (default
    ``calibration.SENSOR_VELOCITY_GATE``): ``tp`` / ``npred`` / ``ngt`` and ``gate``, the gate they were counted with.
    The ceiling moves with the gate, so one counted with another gate (or that does not name its gate) is refused
    rather than written under this gate's counters. When the sensor-velocity gate is on, ``velocity`` (per scored scan,
    the fitted sensor velocity ``(vx, vy)``, :func:`calibration.gate_velocity`) is required.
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
    on = cal.sensor_velocity_gate_on(sensor_velocity_gate)
    if on and (velocity is None or len(velocity) != len(real) or any(v is None for v in velocity)):
        raise ValueError(f"clip {key}: the sensor-velocity gate needs the sensor velocity of every scored scan")
    per_scan: Sequence[Sequence[float] | np.ndarray | None] = (
        list(velocity) if on and velocity is not None else [None] * len(real)
    )
    pairs = [
        (g, cal.gate_gt(r, v, u), float(a))
        for g, r, a, v, u in zip(generated, real, ambiguity, ego_mps, per_scan, strict=True)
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


def _under(path: Path, roots: Sequence[Path]) -> Path | None:
    """The first of ``roots`` that ``path`` lies in once every link on the way is followed (also dangling ones)."""
    real = Path(os.path.realpath(path))
    return next((r for r in roots if real.is_relative_to(Path(os.path.realpath(r)))), None)


def store_motion(path: Path, motion: cal.ClipMotion, no_write_under: Sequence[Path] = ()) -> bool:
    """Write ``motion`` to the cache file ``path`` unless the file exists; whether this call wrote it.

    ``no_write_under``: directories that must not change. A cache folder that links into one of them (the real
    destination of the write) is refused with an error; cache entries that already exist there are still read.

    The file appears atomically (a parallel reader never sees half a file) and the first writer wins: a second writer
    that fitted the clip at the same time leaves the first one's file in place and must read it (:func:`load_motion`),
    so every arm scores against the same motion whatever the scheduling.
    """
    protected = _under(path.parent, no_write_under)
    if protected is not None:
        raise ValueError(
            f"refusing to write the motion cache entry {path}: it resolves into {protected}, which this run must not "
            f"change (a cache folder links into it). Fill the cache first, or use a cache without such links"
        )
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


def motion_entry_record(entry: Path) -> dict[str, str]:
    """What a count file or RadarBench clip records of the cache entry it used: the entry's id (its file stem, a hash of
    the clip key and the ego file's time base and scan timing) and the SHA-256 of its bytes. Entries are never
    rewritten, so the hash names the motion that was actually read."""
    return {"id": entry.stem, "sha256": hashlib.sha256(entry.read_bytes()).hexdigest()}


def require_motion_cache(motion_cache: Path | None, what: str) -> Path:
    """``motion_cache``, or a ``ValueError``: ``what`` uses the fitted radar motion (the ``ceiling_v2`` ceiling and the
    sensor-velocity Doppler gate), and a motion fitted to each arm's own control raster is not the same motion for
    every arm (identical predictions score differently), so the one per-clip cache is required."""
    if motion_cache is None:
        raise ValueError(
            f"{what} needs --motion-cache: the ceiling and the sensor-velocity gate read the radar's fitted motion, "
            "which must be one per clip shared by every arm (fitted to each arm's own map raster it differs between "
            "arms and identical predictions then score differently). Pass one cache directory for all arms; the first "
            "dump of a clip fills it. To reproduce a number published before 2026-11-23 without a cache, score with "
            "the ego-speed gate (--no-sensor-velocity-gate), which keeps the cache optional."
        )
    return motion_cache


def clip_motion_for(
    path: Path,
    sample: dict,
    scans: Sequence[int],
    motion_cache: Path | None = None,
    require_cached: bool = False,
    no_write_under: Sequence[Path] = (),
) -> cal.ClipMotion:
    """The radar's planar motion of a dump's clip, over (at least) scans ``scans[0] - 1 .. scans[-1]``.

    Without ``motion_cache`` the motion is fitted to this dump's map control raster. With it, the clip's cached motion
    is used when there is one, whatever this dump's own raster is; else the motion is fitted over the whole clip and
    cached for the next dump of the clip (``require_cached``: a clip with no cached motion is refused instead, so the
    cache is read only). A cached motion that does not cover the scans is refused. ``no_write_under``: see
    :func:`store_motion`.
    """
    a, ego = sample["a"], dump_ego(sample)
    # Scan times from the ego file only when the loader accepted it for this dump; else the scan index / 50 ms.
    side = Path(str(path)[:-4] + ".ego.json")
    meta = json.loads(side.read_text()) if side.exists() and not sample["ego_sidecar_rejected"] else {}
    n_scans = int(sample["shape"][0])
    cached = None if motion_cache is None else motion_cache_entry(path, sample, motion_cache)
    if cached is not None and not cached.exists() and require_cached:
        raise FileNotFoundError(f"{path}: no cached motion for clip {sample['key']!r} in {motion_cache} ({cached})")
    if cached is not None and not cached.exists():
        others = sorted(p.name for p in cached.parent.glob("*.json")) if cached.parent.is_dir() else []
        if others:
            # the entry id hashes the ego file's time base and scan timing: a dump whose timing sidecar is missing,
            # rejected or different from the other arms' gets another entry (fitted to its own raster), not the clip's
            print(
                f"WARNING: {path}: clip {sample['key']!r} already has cache entries {others} but this dump's timing "
                f"({meta.get('source')!r}, from {side.name}) names a new one ({cached.name}); arms scored with "
                "different entries are not compared on one motion",
                file=sys.stderr,
            )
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
    store_motion(cached, motion, no_write_under)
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
    no_write_under: Sequence[Path] = (),
    *,
    motion: cal.ClipMotion | None = None,
    sensor_velocity_gate: bool | None = None,
) -> dict[str, Any]:
    """``calibration.ceiling_counts_v2`` of a dump's real scans, with the clip's motion (:func:`clip_motion_for`,
    unless ``motion`` is given: the caller already has it, e.g. for the sensor velocity)."""
    a, ego = sample["a"], dump_ego(sample)
    if motion is None:
        motion = clip_motion_for(path, sample, scans, motion_cache, require_cached, no_write_under)
    real = {t: clip_points(sample["real"], t, float(a[t])) for t in range(scans[0] - 1, scans[-1] + 1)}
    out = cal.ceiling_counts_v2(real, ego, a, motion, scans, metric, sensor_velocity_gate)
    return {"tp": out["ceiling_tp"], "npred": out["ceiling_npred"], "ngt": out["ceiling_ngt"], "gate": metric}


def dump_counts(
    path: Path,
    metric: str = METRIC,
    motion_cache: Path | None = None,
    sensor_velocity_gate: bool | None = None,
    no_write_under: Sequence[Path] = (),
) -> dict[str, Any] | None:
    """The count-file row of one dump, or ``None`` when the scorer would skip it.

    A dump without a measured ego speed per scan (``ego_known`` false: the loader fills zeros) is skipped too: the
    official gate and the ceiling's motion both use the ego speed, so zeros would give wrong counts.
    """
    on = cal.sensor_velocity_gate_on(sensor_velocity_gate)
    if on:
        # the sensor-velocity gate reads the fitted motion, which must be one per clip shared by every arm; the
        # ego-speed opt-out (the pre-2026-11-23 definition) keeps the cache optional, as before
        motion_cache = require_motion_cache(motion_cache, "dump_counts (the sensor-velocity gate)")
    sample = sdr.load_sample(Path(path))
    if sample is None or not sample["ego_known"] or len(sample["generated"]) != 1:
        return None
    scans = scored_scans(int(sample["shape"][0]), len(sample["cond"]))
    if scans is None:
        return None
    a, ego = sample["a"], dump_ego(sample)
    # the clip's motion (from the motion cache when there is one) is read once for both sides: the ceiling moves the
    # previous scan by it, and the gate reads its velocity
    motion = clip_motion_for(Path(path), sample, scans, motion_cache, False, no_write_under)
    velocity = [cal.gate_velocity(motion, t, True) for t in scans] if on else None
    row = clip_counts(
        [clip_points(sample["generated"][0], t, float(a[t])) for t in scans],
        [clip_points(sample["real"], t, float(a[t])) for t in scans],
        [float(a[t]) for t in scans],
        [float(ego[t]) for t in scans],
        ceiling_v2_counts(Path(path), sample, scans, metric, motion=motion, sensor_velocity_gate=sensor_velocity_gate),
        key=sample["key"],
        metric=metric,
        velocity=velocity,
        sensor_velocity_gate=sensor_velocity_gate,
    )
    # the count file says which gate it was scored with (dit_headline_kpi refuses to compare arms that differ); the
    # clip_counts row itself stays all counters (RadarBench pools its fields as numbers)
    row[cal.DOPPLER_GATE_VELOCITY_FIELD] = cal.DOPPLER_GATE_VELOCITY[on]
    # which cache entry the motion came from (dit_headline_kpi warns when compared arms recorded different ones)
    if motion_cache is not None:
        row[cal.MOTION_ENTRY_FIELD] = motion_entry_record(motion_cache_entry(Path(path), sample, motion_cache))
    return row


def _write(job: tuple[Path, Path, dict[str, Any] | None, str, Path | None, bool, tuple[Path, ...]]) -> str:
    path, out, cutoff, metric, motion_cache, sensor_velocity_gate, no_write_under = job
    row = dump_counts(path, metric, motion_cache, sensor_velocity_gate, no_write_under)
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
        "rest). REQUIRED with the sensor-velocity gate (the default): the ceiling and the gate read it, and each arm "
        "fitting its own would give identical predictions different scores. Optional with --no-sensor-velocity-gate: "
        "without it each dump's ceiling uses the motion fitted to its own map control raster, as before",
    )
    parser.add_argument(
        "--no-write-under",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="a directory that must not change (repeatable): a motion cache entry that would be written into it, "
        "through a link in the cache, is refused; entries that exist there are still read",
    )
    parser.add_argument(
        "--gate-metric",
        choices=sorted(GATE_PREFIXES),
        default=METRIC,
        help=f"Strict F1 gate (default: {METRIC}, gate v2, official; sn_osnr_sd = gate v1, the counts published "
        "before gate v2)",
    )
    parser.add_argument(
        "--sensor-velocity-gate",
        action=argparse.BooleanOptionalAction,
        default=cal.SENSOR_VELOCITY_GATE,
        help="the Doppler gate follows the radar's fitted sensor velocity (vx, vy) at its mount (default); "
        "--no-sensor-velocity-gate reads the ego speed along the boresight instead, the pre-2026-11-23 definition. "
        "Both sides use the same setting (calibration.SENSOR_VELOCITY_GATE)",
    )
    args = parser.parse_args(argv)
    if args.sensor_velocity_gate and args.motion_cache is None:
        parser.error(
            "--motion-cache is required with the sensor-velocity gate (the default): pass one cache directory for all "
            "arms, or use --no-sensor-velocity-gate to reproduce the pre-2026-11-23 numbers without one"
        )
    if args.motion_cache is not None and args.motion_cache.resolve().is_relative_to(args.out.resolve()):
        parser.error(
            f"--motion-cache {args.motion_cache} must not be inside --out {args.out} (its files are not count files)"
        )
    dumps = sorted(args.dump_dir.rglob("*_radar_kpi.npz"))
    cutoff = cutoff_of(args.dump_dir)
    jobs = [
        (
            p,
            args.out / p.relative_to(args.dump_dir).with_suffix(".json"),
            cutoff,
            args.gate_metric,
            args.motion_cache,
            args.sensor_velocity_gate,
            tuple(args.no_write_under),
        )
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

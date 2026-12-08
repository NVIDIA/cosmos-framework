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

"""Sensor-noise, strict-joint and per-scan radar KPIs of the real DiT's KPI dumps (``*_radar_kpi.npz``).

Every dump is read with ``score_dit_radar.load_sample`` (so stale ego sidecars are refused the same way). The scored
window is the one of ``score_dit_radar``: prefix ``P = max(#clean radar prefix scans, 1)`` and the ``SCORED_SCANS`` (12)
scans ``P .. P+11`` after it; dumps with a shorter window or more than one generated row are skipped. Three conditions
are scored per scan:

* ``dit``: the generated scan;
* ``recon``: the decoded clean tokens (the tokenizer ceiling);
* ``copy``: the last real scan before the window, repeated with its own ``A`` (copy-first, the no-dynamics floor);
* ``real_lag1``: the previous real scan (0.05 s earlier) with its own ``A`` (the real-vs-real ceiling: what a second
  real realisation of the same scene scores).

Per scan the counts are ``evaluation.sensor_noise.score_scan`` with ``strict_radius=2`` (every occupied cell of the
dense clip is a point; Doppler from the phase channels with the true per-scan ``A``; differences wrapped with the GT
scan's ``A``), the primary ``sn_k3_noel`` counts of ``score_scan_primary`` (their additive error histograms are summed
per condition into ``hist``) and the tolerant occupancy counts at radius 2 (``o_pred``, ``o_ref``, ``o_pred_hit``,
``o_ref_hit``).

``counts`` caches one JSON per dump (all per-scan rows) with the dump's path, size and mtime beside it (``.src``). The
cache of an arm mirrors its dump directory over the refreshed iteration range: an entry is re-scored when its dump
changed (e.g., a directory re-sampled in place with the same file names), and removed when its dump no longer exists
(e.g., a re-sample that wrote fewer dumps). A dump directory that does not exist is refused, and removing more than
20% of the arm's entries in the range needs ``--prune`` (an unmounted drive leaves an empty mount point). Readers (``table``, ``pooled_dit_criteria``) use only entries whose dump
still exists unchanged, and refuse entries with no source record. ``table`` pools a window per arm and reports, per
condition, :func:`summarize` and ``summarize_primary`` of the summed counts and the per-horizon F1 (``h = 1..12``, the
h-th scan after the last real scan) with 95% CIs by bootstrap over drives (clip-key prefix), per clean-prefix stratum,
plus the DiT's ``sn_k3_noel`` F1 as a fraction of the real-vs-real ceiling and of copy-first (same bootstrap draws).

usage:
    python -m cosmos_framework.tools.tokenizer.radar.dit_sensor_kpis counts ARM=DUMP_DIR ... --cache DIR
    python -m cosmos_framework.tools.tokenizer.radar.dit_sensor_kpis table ARM ... --cache DIR --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_framework.evaluation.tokenizer.radar import sensor_noise as sn
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy import metrics
from cosmos_framework.tools.tokenizer.radar import score_dit_radar as sdr

K = sdr.SCORED_SCANS
CONDITIONS = ("dit", "copy", "recon", "real_lag1")
F1_KEYS = {"strict": "strict_tp", "sn_k3": "sn_k3_tp", "sn": "sn_tp", sn.PRIMARY: f"{sn.PRIMARY}_tp"}
OCC = ("o_pred", "o_ref", "o_pred_hit", "o_ref_hit")
PREFIX_GROUPS = {"all": None, "0": {0}, "3": {3}, "5": {5}, "any": {3, 5}}
EL, SNR, RCS, SIN, COS, MASK = 0, 1, 2, 3, 4, 5
HIST_PREFIX = f"{sn.PRIMARY}_h_"
MAX_ORPHAN_SHARE = 0.2  # ``counts`` removes more of an arm's cached entries in range only with ``--prune``


def clip_points(clip: np.ndarray, t: int, ambiguity: float) -> dict[str, np.ndarray]:
    """Occupied cells of scan ``t`` of a dense ``[6, T, H, W]`` clip as a metric point cloud."""
    r, c = np.nonzero(clip[MASK, t] >= 0.5)
    el, snr, rcs, sin, cos = (clip[ch, t, r, c] for ch in (EL, SNR, RCS, SIN, COS))  # [N] each
    return sn.points_from_cells(r, c, el, rcs, sin, cos, ambiguity, snr)


def sample_scans(path: str | Path) -> dict[str, Any] | None:
    """Per-scan counts of one dump: ``{key, iteration, prefix, P, moving, ego_known, <condition>: [12 rows], hist}``.

    ``hist[condition]`` holds the summed ``sn_k3_noel`` error histograms of the condition's 12 scans.
    """
    s = sdr.load_sample(Path(path))
    if s is None:
        return None
    t_all, prefix = int(s["shape"][0]), max(len(s["cond"]), 1)
    if t_all - prefix < K or len(s["generated"]) != 1:
        return None
    a = s["a"]
    moving = bool(np.median(s["ego"][prefix : prefix + K]) >= 0.5)
    out: dict[str, Any] = {"key": s["key"], "iteration": s["iteration"], "prefix": len(s["cond"]), "P": prefix,
                           "moving": moving, "ego_known": s["ego_known"]}  # fmt: skip
    window = slice(prefix, prefix + K)
    ref_occ = metrics.occupancy(s["real"][:, window])
    out["hist"] = {}
    for cond in CONDITIONS:
        source = {"recon": s["clean"], "copy": None, "dit": s["generated"][0], "real_lag1": None}[cond]
        if cond == "copy":
            pred_occ = np.repeat(metrics.occupancy(s["real"][:, prefix - 1 : prefix]), K, axis=0)
        elif cond == "real_lag1":
            pred_occ = metrics.occupancy(s["real"][:, prefix - 1 : prefix - 1 + K])
        else:
            pred_occ = metrics.occupancy(source[:, window])
        occ = metrics.tolerant_counts(pred_occ, ref_occ, 2)
        rows, hists = [], []
        for k in range(K):
            t = prefix + k
            gt = clip_points(s["real"], t, float(a[t]))
            if cond == "copy":
                pred = clip_points(s["real"], prefix - 1, float(a[prefix - 1]))
            elif cond == "real_lag1":
                pred = clip_points(s["real"], t - 1, float(a[t - 1]))
            else:
                pred = clip_points(source, t, float(a[t]))
            row = sn.score_scan(pred, gt, float(a[t]), strict_radius=2)
            primary = sn.score_scan_primary(pred, gt, float(a[t]))
            row.update({key: v for key, v in primary.items() if not key.startswith(HIST_PREFIX)})
            hists.append({key: v for key, v in primary.items() if key.startswith(HIST_PREFIX)})
            row.update(o_pred=int(occ["n_pred"][k]), o_ref=int(occ["n_ref"][k]),
                       o_pred_hit=int(occ["pred_hit"][k]), o_ref_hit=int(occ["ref_hit"][k]))  # fmt: skip
            rows.append(row)
        out[cond] = rows
        out["hist"][cond] = sn.sum_counts(hists)
    return out


def sample_totals(scans: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Summed sensor-KPI counts of one dump per condition (the per-scan rows without the occupancy counts, and the
    condition's ``sn_k3_noel`` error histograms)."""
    return {
        cond: sn.sum_counts(
            [
                *({k: v for k, v in row.items() if k not in OCC} for row in scans[cond]),
                scans.get("hist", {}).get(cond, {}),
            ]
        )
        for cond in CONDITIONS
    }


def _f1(tp: float, n_pred: float, n_gt: float) -> float:
    n = n_pred + n_gt
    return 2.0 * tp / n if n else float("nan")


def _f1_occ(p: float, r: float, p_hit: float, r_hit: float) -> float:
    precision = p_hit / p if p else None
    recall = r_hit / r if r else None
    if precision is None or recall is None or precision + recall == 0:
        return 0.0 if (p or r) else float("nan")
    return 2 * precision * recall / (precision + recall)


def _per_horizon(rows: list[list[dict[str, float]]]) -> dict[str, tuple[np.ndarray, float]]:
    """``{metric: (F1 per horizon [12], pooled F1)}`` from per-sample per-scan rows."""
    keys = ("n_gt", "n_pred", *F1_KEYS.values(), *OCC)
    x = np.array([[[row.get(k, 0) for k in keys] for row in sample] for sample in rows], dtype=np.float64)
    ix = {k: i for i, k in enumerate(keys)}
    per = x.sum(axis=0)
    total = per.sum(axis=0)
    out = {}
    for m, key in F1_KEYS.items():
        out[m] = (
            np.array([_f1(per[h, ix[key]], per[h, ix["n_pred"]], per[h, ix["n_gt"]]) for h in range(K)]),
            _f1(total[ix[key]], total[ix["n_pred"]], total[ix["n_gt"]]),
        )
    out["occ"] = (
        np.array([_f1_occ(*(per[h, ix[k]] for k in OCC)) for h in range(K)]),
        _f1_occ(*(total[ix[k]] for k in OCC)),
    )
    return out


def summarize_arm(samples: list[dict[str, Any]], *, reps: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Per condition: pooled sensor KPIs and per-horizon F1 with drive-bootstrap 95% CIs; dit - copy per horizon; the
    DiT's pooled ``sn_k3_noel`` F1 over the real-vs-real ceiling and over copy-first with CIs from the same draws."""
    point = {c: _per_horizon([s[c] for s in samples]) for c in CONDITIONS}
    drives = sorted({s["key"].split("_")[0] for s in samples})
    groups = [np.array([i for i, s in enumerate(samples) if s["key"].split("_")[0] == d]) for d in drives]
    rng = np.random.default_rng(seed)
    draws: dict[str, list] = {c: [] for c in CONDITIONS}
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for c in CONDITIONS:
            draws[c].append(_per_horizon([samples[i][c] for i in idx]))
    out: dict[str, Any] = {"n_samples": len(samples), "n_drives": len(drives)}
    for c in CONDITIONS:
        totals = sn.sum_counts(sample_totals(s)[c] for s in samples)
        out[c] = {"totals": sn.summarize(totals), "totals_primary": sn.summarize_primary(totals)}
        for m in ("occ", *F1_KEYS):
            per, pooled = point[c][m]
            lo, hi = np.nanpercentile(np.array([d[m][0] for d in draws[c]]), [2.5, 97.5], axis=0)
            defined = bool(np.isfinite(per).any())  # every horizon is undefined when no scan has a point
            w = int(np.nanargmin(per)) if defined else None
            out[c][m] = {"per_h": [float(v) for v in per], "per_h_ci95": [[float(a), float(b)] for a, b in zip(lo, hi)],
                         "pooled": float(pooled), "mean_over_h": float(np.nanmean(per)) if defined else None,
                         "weakest": float(per[w]) if w is not None else None,
                         "weakest_h": w + 1 if w is not None else None, "h1": float(per[0]), "h12": float(per[-1])}  # fmt: skip
    out["dit_minus_copy"] = {}
    for m in ("occ", "strict", "sn_k3", sn.PRIMARY):
        d = point["dit"][m][0] - point["copy"][m][0]
        diffs = np.array([a[m][0] - b[m][0] for a, b in zip(draws["dit"], draws["copy"])])
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5], axis=0)
        out["dit_minus_copy"][m] = {"per_h": [float(v) for v in d], "per_h_ci95": [[float(a), float(b)] for a, b in zip(lo, hi)],
                                    "first_h_dit_above_copy": next((h + 1 for h in range(K) if d[h] > 0), None)}  # fmt: skip
    for ref in ("real_lag1", "copy"):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.array([d[sn.PRIMARY][1] / r[sn.PRIMARY][1] for d, r in zip(draws["dit"], draws[ref])])
            value = point["dit"][sn.PRIMARY][1] / point[ref][sn.PRIMARY][1]
        lo, hi = np.nanpercentile(ratios, [2.5, 97.5])
        out[f"dit_over_{ref}"] = {"value": float(value), "ci95": [float(lo), float(hi)]}
    return out


def iteration_of(path: str | Path) -> int | None:
    m = re.search(r"Iter(\d{9})", str(path))
    return int(m.group(1)) if m else None


def source_record(path: str | Path) -> dict[str, Any]:
    """Identity of a dump file for the cache: its absolute path, size and modification time."""
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def write_source_record(entry: str | Path, dump: str | Path, record: dict[str, Any] | None = None) -> None:
    """Write the ``.src`` record of the dump a cache entry was scored from (``record`` when taken before scoring)."""
    Path(entry).with_suffix(".src").write_text(json.dumps(record or source_record(dump)))


def read_source_record(entry: str | Path) -> dict[str, Any] | None:
    """The ``.src`` record of a cache entry; ``None`` when it is missing or in the previous ``size:mtime`` format."""
    try:
        record = json.loads(Path(entry).with_suffix(".src").read_text())
    except (FileNotFoundError, ValueError):
        return None
    return record if isinstance(record, dict) and {"path", "size", "mtime_ns"} <= record.keys() else None


def source_is_current(entry: str | Path) -> bool | None:
    """Whether the dump a cache entry was scored from still exists unchanged (``None``: the entry has no record)."""
    record = read_source_record(entry)
    if record is None:
        return None
    try:
        return source_record(record["path"]) == record
    except FileNotFoundError:
        return False


def _cache_one(job: tuple[str, str]) -> str:
    path, dest = job
    source = source_record(path)  # before scoring: a dump rewritten meanwhile no longer matches and is re-scored
    try:
        result: Any = sample_scans(path)
    except Exception as error:  # noqa: BLE001 - one unreadable dump must not stop the arm
        result = {"error": f"{type(error).__name__}: {error}"}
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_text(json.dumps(result))
    write_source_record(dest, path, source)
    return path


def _dumps_in_scope(arm: str, directory: Path, cache: Path, lo: int, hi: int) -> dict[Path, Path]:
    """``{cache entry: dump}`` of the dumps of ``directory`` with iteration in ``[lo, hi]``."""
    out = {}
    for f in sorted(Path(directory).rglob("*_radar_kpi.npz")):
        it = iteration_of(f)
        if it is not None and lo <= it <= hi:
            out[cache / arm / f"Iter{it:09d}" / (f.name[:-4] + ".json")] = f
    return out


def pending_jobs(arm: str, directory: Path, cache: Path, lo: int, hi: int) -> list[tuple[str, str]]:
    """``(dump, cache entry)`` pairs of the dumps in ``[lo, hi]`` with no entry, or whose entry was scored from another
    version of the file (no ``.src`` record, or another path / size / mtime)."""
    return [
        (str(f), str(dest))
        for dest, f in _dumps_in_scope(arm, directory, cache, lo, hi).items()
        if not (dest.exists() and read_source_record(dest) == source_record(f))
    ]


def remove_orphans(
    arm: str, directory: Path, cache: Path, lo: int, hi: int, prune: bool = False, max_share: float = MAX_ORPHAN_SHARE
) -> list[Path]:
    """Remove the cache entries of ``arm`` with iteration in ``[lo, hi]`` that no dump of ``directory`` in that range
    maps to (the dump was removed, or a re-sample wrote fewer dumps); returns the removed entries. The arm's cache
    mirrors one dump directory: entries outside ``[lo, hi]`` are kept.

    Nothing is removed, and an error is raised, when ``directory`` is not an existing directory (a typo, or a drive
    that is not mounted), or when more than ``max_share`` of the arm's entries in range would go and ``prune`` is not
    set (an empty mount point of an unmounted drive)."""
    if not Path(directory).is_dir():
        raise FileNotFoundError(f"dump directory {directory} of {arm} does not exist or is not a directory")
    current = _dumps_in_scope(arm, directory, cache, lo, hi)
    cached = [
        f for d in sorted((cache / arm).glob("Iter*")) if lo <= int(d.name[4:]) <= hi for f in sorted(d.glob("*.json"))
    ]
    orphans = [f for f in cached if f not in current]
    if orphans and not prune and len(orphans) > max_share * len(cached):
        raise ValueError(
            f"{arm}: {len(orphans)} of {len(cached)} cached entries in [{lo}, {hi}] have no dump in {directory}; "
            f"more than {max_share:.0%} would be removed, so nothing was (check the directory is complete and "
            "mounted, then pass --prune to remove them)"
        )
    for f in orphans:
        f.unlink()
        f.with_suffix(".src").unlink(missing_ok=True)
    return orphans


def cached_entries(cache: Path, arm: str, lo: int = 0, hi: int = 10**9) -> list[tuple[int, dict[str, Any]]]:
    """``(iteration, per-dump result)`` of the cached dumps of ``arm`` with iteration in ``[lo, hi]`` whose dump still
    exists unchanged. Skipped and failed dumps are dropped; entries whose dump was removed or changed since scoring are
    dropped with a warning; an entry with no source record (an older cache) raises: run ``counts`` to refresh it."""
    out, stale = [], 0
    for d in sorted((cache / arm).glob("Iter*")):
        it = int(d.name[4:])
        if not lo <= it <= hi:
            continue
        for f in sorted(d.glob("*.json")):
            current = source_is_current(f)
            if current is None:
                raise ValueError(f"{f} has no source record of its dump: run `counts` to refresh the cache")
            if not current:
                stale += 1
                continue
            s = json.loads(f.read_text())
            if s and "error" not in s:
                if "real_lag1" not in s:
                    raise ValueError(f"{f} predates the sn_k3_noel counts: score the dumps into a new cache")
                out.append((it, s))
    if stale:
        warnings.warn(
            f"{arm}: {stale} cached {'entry' if stale == 1 else 'entries'} skipped, the dump was removed or changed "
            "since it was scored (run `counts` to refresh the cache)",
            stacklevel=2,
        )
    return out


def cached_samples(cache: Path, arm: str, lo: int = 0, hi: int = 10**9) -> list[dict[str, Any]]:
    """Cached per-dump results of ``arm`` with iteration in ``[lo, hi]`` (see :func:`cached_entries`)."""
    return [s for _, s in cached_entries(cache, arm, lo, hi)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser(
        "counts", help="refresh the per-dump cache of each arm from its dump directory (unchanged entries are kept)"
    )
    c.add_argument("runs", nargs="+", help="ARM=DUMP_DIR")
    t = sub.add_parser("table", help="pool cached dumps of a window per arm")
    t.add_argument("arms", nargs="+")
    t.add_argument("--out", type=Path, required=True)
    for q in (c, t):
        q.add_argument("--cache", type=Path, required=True)
        q.add_argument("--min-iter", type=int, default=0)
        q.add_argument("--max-iter", type=int, default=10**9)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument(
        "--prune",
        action="store_true",
        help=f"remove cached entries without a dump even when they are more than {MAX_ORPHAN_SHARE:.0%} of the range",
    )
    args = p.parse_args()
    if args.command == "counts":
        for spec in args.runs:
            arm, directory = spec.split("=", 1)
            removed = remove_orphans(arm, Path(directory), args.cache, args.min_iter, args.max_iter, args.prune)
            jobs = pending_jobs(arm, Path(directory), args.cache, args.min_iter, args.max_iter)
            with Pool(args.workers) as pool:
                for _ in pool.imap_unordered(_cache_one, jobs, chunksize=1):
                    pass
            print(arm, "scored", len(jobs), "removed", len(removed), flush=True)
        return
    result = {}
    for arm in args.arms:
        samples = cached_samples(args.cache, arm, args.min_iter, args.max_iter)
        row: dict[str, Any] = {"window": [args.min_iter, args.max_iter], "by_prefix": {}}
        for group, keep in PREFIX_GROUPS.items():
            chosen = [s for s in samples if keep is None or s["prefix"] in keep]
            if len(chosen) >= 4:
                row["by_prefix"][group] = summarize_arm(chosen)
        result[arm] = row
        print(arm, len(samples), "samples", flush=True)
    args.out.write_text(json.dumps(result, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()

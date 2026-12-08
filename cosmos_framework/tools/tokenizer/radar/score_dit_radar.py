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

"""Radar KPIs of the real Cosmos3 DiT's drawn samples (EveryNDrawSample radar_kpi_dump npz files).

Each npz is one drawn joint sample: sparse rows (control map, real radar target, decoded clean target tokens, generated
radar per guidance), the true per-scan A, decoded A_hat (phase_plus_a tokenizers), the radar clean-prefix frames, ego
speed per scan, clip key. Scored with the dit-proxy ConditionScorer (radar_tokenizer.dit_proxy.metrics):

  prefix P = number of clean radar target frames (>= 1: with no clean prefix the first real scan is used as a 1-scan
             oracle prefix and dropped from scoring for every condition)
  scored   = target frames P..P+11 (12 scans, 0.6 s; shorter windows skipped)
  recon    = decoded clean tokens            -- tokenizer ceiling
  copy     = real scan P-1 repeated          -- no-dynamics floor ("copy-last")
  dit      = each generated row
dit_skill = (F1_dit - F1_copy) / (F1_recon - F1_copy) at radii 0 and 2, with clip-level (unpaired) bootstrap 95% CIs
overall and per stratum (moving/stopped ego, with/without a clean radar prefix); point ratio, Doppler W1 (true A and, plus_a,
decoded A_hat), static-world consistency (moving scans, sign calibrated on the real scans), A 3-cycle metrics.

usage: python -m cosmos_framework.tools.tokenizer.radar.score_dit_radar --runs LABEL=DIR [LABEL=DIR ...] --out OUT.json [--min-iter N] [--max-iter N]
DIR is searched recursively for *_radar_kpi.npz (Iter<NNNNNNNNN> in the path gives the iteration).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy import metrics


def dense(npz, row: int, shape) -> np.ndarray:
    """Sparse row -> native clip [6, T, H, W] float32 (empty cells 0, mask channel 5)."""
    t, h, w = (int(v) for v in shape)
    clip = np.zeros((6, t, h, w), np.float32)
    index = npz[f"row{row}_index"].astype(np.int64)
    if index.size:
        values = npz[f"row{row}_values"].astype(np.float32)
        clip[:5, index[:, 0], index[:, 1], index[:, 2]] = values.T
        clip[5, index[:, 0], index[:, 1], index[:, 2]] = 1.0
    return clip


def rows_by_role(labels: list[str]) -> dict[str, list[int]]:
    roles: dict[str, list[int]] = {"real": [], "clean": [], "generated": [], "control": []}
    for i, label in enumerate(labels):
        if label.startswith("real ") or label.startswith("conditioned "):
            roles["real"].append(i)
        elif label.startswith("decoded clean"):
            roles["clean"].append(i)
        elif label.startswith("generated"):
            roles["generated"].append(i)
        elif label.endswith("control signal"):
            roles["control"].append(i)
    return roles


# A DiT reading the multiview Lance table dumps a Lance url instead of a WebDataset shard url (lance_radar_multiview_source.
# LanceRadarSampleUrl): ``lance+<table>?version=..&sample_id=..&column=..&data_uri=..&byte_offset=..&byte_length=..``.
LANCE_URL_SCHEME = "lance+"
# The multiview Lance table's radar columns and the clock each one places its scans at.
LANCE_RADAR_TIME_BASE = {
    "radar_tokenizer_ars620_v1_assets": "host",
    "radar_tokenizer_ars620_sensortime_v1_assets": "sensor",
}
_LANCE_ASSET_FIELDS = ("data_uri", "byte_offset", "byte_length")
# The host-time fallback is loud: a window scored at host time because some samples have no usable sensor-time ego speed
# reports ``ego_host_fallback_samples`` and logs it; ``score(..., require_sensor_ego=True)`` (--require-sensor-ego)
# makes it fail.


# How the ego-file builder maps dump scans to radar cycles on a camera frame with two cycles: 2 = the window's first
# frame starts at its last cycle (as the producer does), every other frame at its first.
CYCLE_MAPPING = 2

# How the dump producer (multiview_dataset._radar_scan_ego_speed) writes the speeds of two scans on one camera frame:
# - "per_cycle": each scan its own cycle's speed (scans matched in manifest order). Main from Sync 6 (bdb8b791a52) and
#   legacy from tracked change (both 2026-11-09).
# - "frame_last": both scans the frame's last cycle's speed (looked up by camera frame). Dumps made before those.
# The two differ only on a doubled frame after the window's first (the window starts at its first frame's last cycle,
# so there both give that cycle's own speed). A dump is checked against both and must follow one of them throughout;
# the ego-file builder records which one (``dump_speed_rule``).
DUMP_SPEED_RULES = ("per_cycle", "frame_last")


class SensorEgoMissing(RuntimeError):
    """A window would fall back to host-time ego speeds while sensor time is required."""


def parse_lance_url(url: str) -> dict[str, str] | None:
    """The fields of a Lance dump url (plus ``table_uri``), or None for a WebDataset shard url."""
    from urllib.parse import parse_qsl

    if not url.startswith(LANCE_URL_SCHEME) or "?" not in url:
        return None
    table_uri, query = url[len(LANCE_URL_SCHEME) :].split("?", 1)
    return {"table_uri": table_uri, **dict(parse_qsl(query, keep_blank_values=True))}


def url_identity_error(meta_url: str, dump_url: str) -> str | None:
    """None when the file's url names the dump's source, else a reason.

    WebDataset urls must be equal. Two Lance urls name the same source when they name the same row (``sample_id``) of
    the same table and radar ``column`` or, failing that, the same radar asset (``data_uri`` / ``byte_offset`` /
    ``byte_length``); the table version may differ. When both urls name a radar asset, it must be the same one.
    """
    if meta_url == dump_url:
        return None
    a, b = parse_lance_url(meta_url), parse_lance_url(dump_url)
    if a is None or b is None:
        return f"url {meta_url} != dump url {dump_url}"
    # The same row is the same source only through the same table and radar column: the host-time and sensor-time
    # columns of one row map the same camera frames to different physical scans.
    same_row = a.get("sample_id") and a.get("sample_id") == b.get("sample_id")
    both_assets = all(a.get(f) and b.get(f) for f in _LANCE_ASSET_FIELDS)
    same_asset = all(a.get(f) for f in _LANCE_ASSET_FIELDS) and all(a.get(f) == b.get(f) for f in _LANCE_ASSET_FIELDS)
    if both_assets and not same_asset:  # a later table version can point the same row at other radar bytes
        return f"Lance row {a.get('sample_id')}: radar asset differs from the dump's"
    if same_row and a.get("table_uri") == b.get("table_uri") and a.get("column") == b.get("column"):
        return None
    if same_asset:
        return None
    return f"Lance row / radar asset {a.get('sample_id')} != dump's {b.get('sample_id')}"


def record_host_fallback(samples: list[dict], out: dict, require_sensor_ego: bool = False) -> None:
    """Count (and, when sensor time is required, refuse) a window scored at host time for lack of sensor-time ego."""
    missing = [s for s in samples if s.get("ego_sensor") is None]
    if not missing:
        return
    out["ego_host_fallback_samples"] = len(missing)
    message = (
        f"[ego-time] HOST-TIME FALLBACK: {len(missing)}/{len(samples)} samples lack a usable sensor-time ego-speed file "
        f"(e.g. {missing[0].get('path')}); the window is scored at host time"
    )
    print(message, file=sys.stderr, flush=True)
    if require_sensor_ego:
        raise SensorEgoMissing(f"{message} -- refused (sensor time required)")


def refuse_scan_fallback(samples: list[dict], require_sensor_ego: bool = False) -> None:
    """When sensor time is required, refuse a window whose sensor-time speeds were partly filled with host speeds."""
    scans = int(sum(s.get("ego_fallback", 0) for s in samples))
    if scans and require_sensor_ego:
        example = next(s for s in samples if s.get("ego_fallback", 0))
        raise SensorEgoMissing(
            f"[ego-time] {scans} scans of the sensor-time window use host-time speeds (e.g. {example.get('path')}) "
            "-- refused (sensor time required)"
        )


def sidecar_identity_error(meta: dict, npz) -> str | None:
    """``None`` when an ego sidecar belongs to this dump, else the reason it does not.

    A sidecar describes one dump: its ``key``, its source shard ``url`` and time base ``source`` (both required when the
    dump records its url) and (when recorded) its
    ``radar_frame_indices`` and per-scan ``host_timestamp_us``. A KPI dump directory can be re-sampled in
    place (same file names, other clips); a sidecar written for the earlier dump then describes another
    clip, and a length check alone would accept it whenever the scan counts agree.
    """
    key = str(npz["key"])
    if "key" not in meta:
        return "sidecar has no key"
    if meta["key"] != key:
        return f"key {meta['key']} != dump key {key}"
    if "url" in npz.files:
        # A dump that records its source must be matched by a file that records it too, and the file's time base:
        # without them the file's speeds cannot be checked against this dump (a re-sampled dump of the same key).
        if meta.get("url") is None or meta.get("source") not in ("host", "sensor"):
            return "sidecar does not record its source url and time base"
        why = url_identity_error(str(meta["url"]), str(npz["url"]))
        if why is not None:
            return why
    if meta.get("radar_frame_indices") is not None and "radar_frame_indices" in npz.files:
        frames = [round(float(x)) for x in npz["radar_frame_indices"].tolist()]
        if [int(f) for f in meta["radar_frame_indices"]] != frames:
            return "radar_frame_indices differ from the dump"
    timestamps = meta.get("host_timestamp_us")
    if timestamps is not None and len(timestamps) != int(npz["shape"][0]):
        return f"{len(timestamps)} scan timestamps != {int(npz['shape'][0])} dump scans"
    if meta.get("dump_ego_consistent") is False:
        return "its speeds do not reproduce the dump's own (dump_ego_consistent: false)"
    named = (
        LANCE_RADAR_TIME_BASE.get((parse_lance_url(str(npz["url"])) or {}).get("column"))
        if "url" in npz.files
        else None
    )
    if named is not None and meta.get("source") != named:
        return f"built from the {meta.get('source')} time base, but the dump reads the {named}-time radar column"
    if meta.get("cycle_mapping") != CYCLE_MAPPING:
        if first_frame_gap(meta):
            return "it may map the window's first camera frame to the wrong radar cycle (built before cycle_mapping 2)"
        mapped = [i for i in meta.get("scan_index") or [] if i is not None]
        if len(mapped) != len(set(mapped)):  # the rule before two cycles on one frame were told apart
            return "it maps two scans to one radar cycle (built before cycle_mapping 2)"
    return sidecar_speed_error(meta, npz)


def first_frame_gap(meta: dict) -> bool:
    """Whether the radar cycles skip one right after the scans on the window's first camera frame.

    Files built before :data:`CYCLE_MAPPING` 2 mapped a window starting on a camera frame with two radar cycles to the
    frame's first cycle, while the producer starts at its last; such a file skips a cycle right there. A file without
    that skip maps the same way under both rules.
    """
    frames, idx = meta.get("radar_frame_indices") or [], meta.get("scan_index") or []
    if not frames or len(idx) != len(frames):
        return False
    n = frames.count(frames[0])
    return n < len(idx) and idx[n - 1] is not None and idx[n] is not None and idx[n] - idx[n - 1] != 1


def sidecar_speed_error(meta: dict, npz) -> str | None:
    """``None`` unless the file's speeds of its own time base (``source``) differ from the dump's ``radar_ego_speed``
    or none of them is mapped.

    The builder records ``dump_ego_consistent`` when it writes a file; this rechecks it against the dump as it is now,
    so a dump re-sampled in place from the other time base cannot inherit a stale file. Files without ``source`` or a
    dump without speeds are not checked.

    The file keeps each cycle's own speed; the dump's speeds on a camera frame with two scans depend on the producer
    that wrote it (:data:`DUMP_SPEED_RULES`), so the dump is compared with what either producer writes from the file's
    speeds. A scan whose producer speed is unknown (null in the file) is not compared.
    """
    side = {"host": "ego_host", "sensor": "ego_sensor"}.get(meta.get("source"))
    if side is None or "radar_ego_speed" not in npz.files or meta.get(side) is None:
        return None
    dump = [float(v) for v in npz["radar_ego_speed"].tolist()]
    vals = meta[side]
    if len(vals) != len(dump):
        return f"{len(vals)} {side} speeds != {len(dump)} dump speeds"
    candidates = {"per_cycle": list(vals)}
    frames = meta.get("radar_frame_indices")
    if frames is not None and len(frames) == len(vals):
        last = {int(f): i for i, f in enumerate(frames)}  # the last scan on each camera frame
        # The frame's last cycle's speed can be null (e.g. an edge scan outside the sensor-time pose window): that
        # scan is then unmapped under this rule, like a scan with no speed of its own.
        candidates["frame_last"] = [
            None if v is None else vals[last[int(f)]] for v, f in zip(vals, frames, strict=True)
        ]
    rules, mapped, bad = dump_speed_rules(candidates, dump)
    if not mapped:
        return f"no scan of the file maps to the dump ({side} all null)"
    return None if rules else f"{bad} {side} speeds differ from the dump's radar_ego_speed"


def finite_speed(value: object) -> float | None:
    """A file's or dump's speed of one scan, or ``None`` when it has none: null, NaN and infinity are no speed (never
    a matching or an available value)."""
    if value is None:
        return None
    speed = float(value)  # type: ignore[arg-type]  # a non-number raises: the file is refused as unreadable
    return speed if math.isfinite(speed) else None


def dump_speed_rules(candidates: dict[str, list], dump: list[float]) -> tuple[list[str], int, int]:
    """Which producer rules reproduce the dump's speeds: ``(matching rules, mapped scans, fewest mismatches)``.

    ``candidates`` maps a rule of :data:`DUMP_SPEED_RULES` to the speeds that producer writes, per dump scan; None is a
    scan that rule cannot place (not compared), and so is a non-finite speed on either side (:func:`finite_speed`). A
    rule matches when it maps at least one scan and every mapped scan is within 1e-3 m/s of the dump's.
    """
    matching, mapped, fewest = [], 0, None
    for rule, values in candidates.items():
        both = [(finite_speed(v), finite_speed(d)) for v, d in zip(values, dump, strict=False)]
        pairs = [(v, d) for v, d in both if v is not None and d is not None]
        bad = sum(abs(v - d) >= 1e-3 for v, d in pairs)
        if pairs and not bad:
            matching.append(rule)
        mapped = max(mapped, len(pairs))
        fewest = bad if fewest is None else min(fewest, bad)
    return matching, mapped, fewest or 0


def load_sample(path: Path, rows: bool = True) -> dict | None:
    """One dump's sample, or ``None`` when it cannot be scored.

    ``rows=False`` leaves out the dense ``real`` / ``clean`` / ``generated`` rows (``with_rows`` loads them when the
    sample is scored): a 19-scan 1024x1024 dump expands to ~1.4 GiB of dense rows, so a run's samples are listed
    without them and scored one at a time.
    """
    npz = np.load(path, allow_pickle=False)
    labels = [str(v) for v in npz["labels"]]
    roles = rows_by_role(labels)
    if len(roles["real"]) != 1 or len(roles["clean"]) != 1 or not roles["generated"]:
        return None
    shape = npz["shape"]
    a = npz["true_a"].astype(np.float64)
    ego = npz["radar_ego_speed"].astype(np.float64) if "radar_ego_speed" in npz.files else None
    ego_known = ego is not None and ego.size == int(shape[0])
    if not ego_known:
        # Dumps of the first DiT arms lack the per-scan ego speed: score without the static-consistency KPI
        # (placeholder zeros; every static field and the moving/stopped strata are dropped from the output).
        ego = np.zeros(int(shape[0]))
    if a.size != int(shape[0]):
        return None
    cond = [int(c) for c in npz["condition_frames"].tolist()]
    gen_a = [
        npz[f"generated{k}_a_hat"] if f"generated{k}_a_hat" in npz.files else None
        for k in range(len(roles["generated"]))
    ]
    # Optional per-scan ego speed at sensor time from a `<dump>.ego.json` sidecar ({"key", "ego_sensor": [m/s or null
    # per scan], ...}). Scans with no sensor-time match (an edge scan outside the sensor-time pose window, or one of the
    # ~90 clips that are .missing in the sensor-time data) fall back to the host speed, per scan; the count is reported
    # per window. A sidecar that does not belong to this dump (``sidecar_identity_error``) is refused: the sample is
    # scored as if it had none, and the refusal is logged and counted.
    ego_sensor, ego_fallback, sidecar_rejected = None, 0, False
    # The dump's speeds are host-time unless its sidecar says the dump reads the sensor-time radar (``source``); then
    # the host-time speeds (the ``*_host`` diagnostics, and the fallback of a scan without a sensor-time speed) come
    # from the sidecar's ``ego_host``, per scan, and only a scan without either keeps the dump's speed.
    ego_host = ego
    side = Path(str(path)[:-4] + ".ego.json")
    if side.exists() and ego_known:
        try:
            meta = json.loads(side.read_text())
            why = sidecar_identity_error(meta, npz)
            host_vals = meta.get("ego_host") if why is None and meta.get("source") == "sensor" else None
            if host_vals is not None and len(host_vals) == int(shape[0]):
                host_vals = [finite_speed(v) for v in host_vals]
                ego_host = np.asarray([ego[i] if v is None else v for i, v in enumerate(host_vals)], dtype=np.float64)
            # A non-finite speed (NaN, infinity) is no sensor-time speed: that scan falls back like a null one.
            vals = [] if why is not None else [finite_speed(v) for v in meta.get("ego_sensor") or []]
            # A file without a single sensor-time value is no sensor-time file: the window stays at host time.
            if len(vals) == int(shape[0]) and any(v is not None for v in vals):
                ego_fallback = sum(v is None for v in vals)
                ego_sensor = np.asarray([ego_host[i] if v is None else v for i, v in enumerate(vals)], dtype=np.float64)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            # A malformed file never stops the scoring run: it is refused like a file of another dump.
            why = f"unreadable ({type(error).__name__}: {error})"
            ego_sensor, ego_fallback, ego_host = None, 0, ego
        if why is not None:
            sidecar_rejected = True
            print(f"[ego-sidecar] REJECTED {side}: {why}", file=sys.stderr, flush=True)
    m = re.search(r"Iter(\d{9})", str(path))
    sample = {
        "path": str(path),
        "iteration": int(m.group(1)) if m else -1,
        "key": str(npz["key"]),
        "shape": shape,
        "a": a,
        "ego": ego,
        "cond": cond,
        "ego_known": ego_known,
        "ego_host": ego_host,
        "ego_sensor": ego_sensor,
        "ego_fallback": ego_fallback,
        "ego_sidecar_rejected": sidecar_rejected,
        "clean_a_hat": npz["clean_a_hat"] if "clean_a_hat" in npz.files else None,
        "gen_a_hat": gen_a,
    }
    return with_rows(sample) if rows else sample


def with_rows(sample: dict, roles: tuple[str, ...] = ("real", "clean", "generated")) -> dict:
    """``sample`` with its dense rows of ``roles`` ([6,T,H,W] each; ``generated`` a list), read from its dump when
    absent. The caller drops the result after scoring the sample, so at most one sample's rows are held at a time."""
    missing = [role for role in roles if role not in sample]
    if not missing:
        return sample
    with np.load(sample["path"], allow_pickle=False) as npz:
        index = rows_by_role([str(v) for v in npz["labels"]])
        rows = {
            role: [dense(npz, r, sample["shape"]) for r in index[role]]
            if role == "generated"
            else dense(npz, index[role][0], sample["shape"])
            for role in missing
        }
    return sample | rows


# --- point-cloud KPIs (additive, 2026-10-20) --------------------------------------------------------------------------------
# joint F1: one-to-one maximum bipartite matching of occupied cells, a pair being feasible when it lies within +-2 cells in range
#   and azimuth AND its wrapped radial-velocity difference (both decoded with the scan's true A) is <= 0.3 m/s; precision /
#   recall / F1 from the matched count. occupancy one-to-one: the same matching without the Doppler condition.
# loose Radar-Bench F1 (context vs VRAD numbers only; saturated, see radarbench/REVIEW.md): many-to-one "any feasible
#   neighbour" in Cartesian BEV XY with Radar Bench's per-GT-point gates (strict <): spatial 1 + 3 sqrt(0.15^2 + (R sigma_az)^2) m,
#   sigma_az 0.1 deg up to 15 deg rising linearly to 0.5 deg at 60 deg; RCS 3 (2.8 + 0.06 max(rcs, 0)) dBsm; Doppler
#   1 + 2 min(0.15 + 0.15 |v|, 3.5) m/s on plain (not wrap-aware) velocity differences, as Radar Bench does.
JOINT_RADIUS_CELLS = 2
JOINT_DOPPLER_MPS = 0.3
RCS_NORM = (-50.0, -7.6, 50.0)  # constants/normalization.json 'rcs' lo / mid / hi (dBsm), radar channel RADIOMETRIC_B


def _rcs_dbsm(y):
    lo, mid, hi = RCS_NORM
    return np.where(y < 0.0, mid + y * (mid - lo), mid + y * (hi - mid))


def _point_counts(pred: np.ndarray, ref: np.ndarray, a: np.ndarray, a_pred: np.ndarray | None = None) -> dict:
    """Summed counts over scans for one condition: one-to-one occupancy / joint matching and loose Radar-Bench NN.

    ``a`` [T] is the reference scans' own A; ``a_pred`` [T] the A the predicted phases were stored with when it
    differs (the copy baseline repeats an earlier scan, whose phase belongs to that scan's A). Wrapped differences use
    the reference scan's A."""
    a_pred = a if a_pred is None else a_pred
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    from scipy.spatial import cKDTree

    from cosmos_framework.data.tokenizer.radar.grid import cell_centres

    rng_c, az_c = cell_centres()
    out = dict(n_pred=0, n_ref=0, occ_matched=0, joint_matched=0, rb_pred_hit=0, rb_ref_hit=0)
    po, ro = metrics.occupancy(pred), metrics.occupancy(ref)
    vp, vr = metrics.radial_velocity(pred, a_pred), metrics.radial_velocity(ref, a)
    for t in range(po.shape[0]):
        pr, pc = np.nonzero(po[t])
        rr, rc = np.nonzero(ro[t])
        out["n_pred"] += pr.size
        out["n_ref"] += rr.size
        if not pr.size or not rr.size:
            continue
        # candidate pairs within +-R cells (KD-tree on integer cell coords, Chebyshev metric)
        tree = cKDTree(np.c_[pr, pc])
        pairs = tree.query_ball_point(np.c_[rr, rc], r=JOINT_RADIUS_CELLS, p=np.inf)
        rows = np.repeat(np.arange(rr.size), [len(x) for x in pairs])
        cols = np.fromiter((j for x in pairs for j in x), dtype=np.int64, count=rows.size)
        if rows.size:
            occ = csr_matrix((np.ones(rows.size), (rows, cols)), shape=(rr.size, pr.size))
            out["occ_matched"] += int((maximum_bipartite_matching(occ, perm_type="column") >= 0).sum())
            dv = np.abs(metrics.wrap(vr[t][rr[rows], rc[rows]] - vp[t][pr[cols], pc[cols]], np.full(rows.size, a[t])))
            keep = dv <= JOINT_DOPPLER_MPS
            if keep.any():
                jm = csr_matrix((np.ones(int(keep.sum())), (rows[keep], cols[keep])), shape=(rr.size, pr.size))
                out["joint_matched"] += int((maximum_bipartite_matching(jm, perm_type="column") >= 0).sum())

        # loose Radar-Bench any-neighbour matching in Cartesian XY
        def xy(r, c):
            R, th = rng_c[r], az_c[c]
            return np.c_[R * np.cos(th), R * np.sin(th)], R, th

        gxy, gR, gth = xy(rr, rc)
        pxy, _, _ = xy(pr, pc)
        sig = np.deg2rad(np.interp(np.abs(np.rad2deg(gth)), [0, 15, 60], [0.1, 0.1, 0.5]))
        g_sp = 1.0 + 3.0 * np.sqrt(0.15**2 + (gR * sig) ** 2)
        g_rcs_val = _rcs_dbsm(ref[2, t][rr, rc])
        p_rcs = _rcs_dbsm(pred[2, t][pr, pc])
        g_rcs = 3.0 * (2.8 + 0.06 * np.maximum(g_rcs_val, 0.0))
        g_v = vr[t][rr, rc]
        p_v = vp[t][pr, pc]
        g_dop = 1.0 + 2.0 * np.minimum(0.15 + 0.15 * np.abs(g_v), 3.5)
        ptree = cKDTree(pxy)
        cand = ptree.query_ball_point(gxy, r=float(g_sp.max()))
        gi = np.repeat(np.arange(rr.size), [len(x) for x in cand])
        pj = np.fromiter((j for x in cand for j in x), dtype=np.int64, count=gi.size)
        ok = (
            (np.linalg.norm(pxy[pj] - gxy[gi], axis=1) < g_sp[gi])
            & (np.abs(p_rcs[pj] - g_rcs_val[gi]) < g_rcs[gi])
            & (np.abs(p_v[pj] - g_v[gi]) < g_dop[gi])
        )
        ref_hit = np.zeros(rr.size, bool)
        pred_hit = np.zeros(pr.size, bool)
        ref_hit[gi[ok]] = True
        pred_hit[pj[ok]] = True
        out["rb_ref_hit"] += int(ref_hit.sum())
        out["rb_pred_hit"] += int(pred_hit.sum())
    return out


def _prf(n_pred, n_ref, matched_pred, matched_ref=None):
    matched_ref = matched_pred if matched_ref is None else matched_ref
    p = matched_pred / n_pred if n_pred else None
    r = matched_ref / n_ref if n_ref else None
    if p is None or r is None:
        # One population empty: nothing in the other side can be matched, so F1 is 0; undefined only when both are empty.
        f = None if not n_pred and not n_ref else 0.0
    else:
        f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {"precision": p, "recall": r, "f1": f}


def _point_summary(c: dict) -> dict:
    return {
        "occ_one_to_one_r2": _prf(c["n_pred"], c["n_ref"], c["occ_matched"]),
        "joint_r2_v0.3": _prf(c["n_pred"], c["n_ref"], c["joint_matched"]),
        "rb_loose_nn": _prf(c["n_pred"], c["n_ref"], c["rb_pred_hit"], c["rb_ref_hit"]),
        "point_counts": c,
    }


SCORED_SCANS = 12  # fixed K after the prefix (ConditionScorer keeps per-step counts); shorter windows are skipped


def score(samples: list[dict], radii=(0, 2), workers: int = 1, require_sensor_ego: bool = False) -> dict:
    """Score with static/moving classification at SENSOR time when every sample has sensor-time ego speeds (user
    2026-10-22), keeping the host-time static KPIs alongside under ``*_host`` keys; host time otherwise.

    With ``require_sensor_ego`` a window that would fall back to host-time speeds raises :class:`SensorEgoMissing`
    instead, and the result records ``ego_require_sensor``.
    """
    host = _score([dict(s, ego=s["ego_host"]) for s in samples], radii, points=True, workers=workers)
    if require_sensor_ego:  # present only when set, so default results are unchanged
        host["ego_require_sensor"] = True
    if not host.get("scored_windows", 1):
        return host
    rejected = int(sum(bool(s.get("ego_sidecar_rejected")) for s in samples))
    if rejected:  # present only when a sidecar was refused, so rows built from valid sidecars are unchanged
        host["ego_sidecar_rejected"] = rejected
    if not samples or any(s.get("ego_sensor") is None for s in samples):
        host["ego_time"] = "host"
        record_host_fallback(samples, host, require_sensor_ego)
        return host
    refuse_scan_fallback(samples, require_sensor_ego)
    sensor = _score([dict(s, ego=s["ego_sensor"]) for s in samples], radii, points=False, workers=workers)
    out = dict(host)
    # Static / stratum keys exist only for the categories present, which can differ between the host and the sensor
    # clock (e.g. every scan stopped at host time, some moving at sensor time): take the union, host keys first.
    for cond in ("recon", "copy", "dit"):
        out[cond] = dict(host[cond])
        keys = [k for k in host[cond] if k.startswith("static_fraction")]
        keys += [k for k in sensor[cond] if k.startswith("static_fraction") and k not in host[cond]]
        for key in keys:
            out[cond][key + "_host"] = host[cond].get(key)
            out[cond][key] = sensor[cond].get(key)
    boot = dict(host["bootstrap"])
    keys = [k for k in host["bootstrap"] if k.endswith(("/moving", "/stopped"))]
    keys += [k for k in sensor["bootstrap"] if k.endswith(("/moving", "/stopped")) and k not in host["bootstrap"]]
    for key in keys:
        boot[key + "_host"] = host["bootstrap"].get(key)
        boot[key] = sensor["bootstrap"].get(key)
    out["bootstrap"] = boot
    out["static_sign_host"] = host["static_sign"]
    out["static_sign"] = sensor["static_sign"]
    # The static KPIs above are the sensor clock's, so its availability note is the one that applies; the host note
    # (e.g. no moving scans at host time) is kept under *_host like the host fractions.
    out.pop("static_consistency", None)
    if "static_consistency" in host:
        out["static_consistency_host"] = host["static_consistency"]
    if "static_consistency" in sensor:
        out["static_consistency"] = sensor["static_consistency"]
    out["ego_time"] = "sensor"
    out["ego_sensor_host_fallback_scans"] = int(sum(s.get("ego_fallback", 0) for s in samples))
    return out


def _static_counts(sample: dict) -> dict[str, tuple[int, int]]:
    """Static-sign calibration counts of one sample's real scans (its dense real row is dropped on return)."""
    real = with_rows(sample, ("real",))["real"]  # [6,T,H,W]
    return metrics.static_inliers(
        metrics.radial_velocity(real, sample["a"]), metrics.occupancy(real), sample["a"], sample["ego"]
    )


def _in_order(fn: Callable, items: Iterable, pool: Executor, ahead: int) -> Iterator:
    """``map(fn, items)`` on ``pool``, lazily and in input order, with at most ``ahead`` items in flight (bounded memory
    for results waiting on an earlier one). A worker that dies (OOM kill, signal) raises ``BrokenProcessPool`` here
    instead of leaving the run waiting."""
    it, pending = iter(items), deque()
    try:
        for item in it:
            pending.append(pool.submit(fn, item))
            if len(pending) >= ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


STATIC_SIGN_CLIPS = 64  # clips with moving real scans used to calibrate the static-world sign


def static_sign_calibration(
    samples: list[dict], limit: int = STATIC_SIGN_CLIPS, pool: Executor | None = None, ahead: int = 1
) -> tuple[float | None, dict, int]:
    """Static-world sign from the first ``limit`` samples that have moving real scans with points, in input order.

    Samples whose scans are all stopped carry no evidence for the sign and are skipped, so the result does not depend
    on where they sit in the input. ``(None, fractions, 0)`` when no sample has moving evidence. With a ``pool`` the
    per-sample counts are computed in parallel and consumed in input order (same result). At most as many samples are
    in flight as could still be needed (``limit`` minus the evidence found so far, and at most ``ahead``), so the
    parallel path never reads a sample the serial one would not.
    """
    used = []
    if pool is None:
        for counts in map(_static_counts, samples):
            if counts["+1"][1] or counts["-1"][1]:
                used.append(counts)
                if len(used) == limit:
                    break
    else:
        it, pending = iter(samples), deque()
        while len(used) < limit:
            while len(pending) < min(ahead, limit - len(used)) and (sample := next(it, None)) is not None:
                pending.append(pool.submit(_static_counts, sample))
            if not pending:
                break
            counts = pending.popleft().result()
            if counts["+1"][1] or counts["-1"][1]:
                used.append(counts)
    sign, fractions = metrics.static_sign_from_counts(used)
    return (sign if used else None), fractions, len(used)


def _add_window(
    sample: dict, scorers: dict[str, metrics.ConditionScorer], pts: dict[str, list[dict]], points: bool
) -> dict[str, bool] | None:
    """Score one sample's window into ``scorers`` / ``pts``; its stratum, or ``None`` when the window is too short.

    The sample's dense rows are loaded here and dropped on return, so scoring a run holds one sample's rows at a time.
    """
    t = int(sample["shape"][0])
    prefix = max(len(sample["cond"]), 1)
    if t - prefix < SCORED_SCANS:
        return None
    s = with_rows(sample)
    sl = slice(prefix, prefix + SCORED_SCANS)
    ref, a, e = s["real"][:, sl], s["a"][sl], s["ego"][sl]  # [6,K,H,W], [K], [K]
    extra = {"window_ambiguity": s["a"], "first_index": prefix, "group": s["key"]}
    clean_a = None if s["clean_a_hat"] is None else np.asarray(s["clean_a_hat"])[sl]
    scorers["recon"].add(s["clean"][:, sl], ref, a, e, a_hat=clean_a, **extra)
    if points:
        pts["recon"].append(_point_counts(s["clean"][:, sl], ref, a))
    copy = np.repeat(s["real"][:, prefix - 1 : prefix], SCORED_SCANS, axis=1)  # [6,K,H,W]
    scorers["copy"].add(copy, ref, a, e, pred_ambiguity=np.repeat(s["a"][prefix - 1], SCORED_SCANS), group=s["key"])
    if points:
        pts["copy"].append(
            _point_counts(copy, ref, a, np.repeat(s["a"][prefix - 1], SCORED_SCANS))
        )  # [copyfix] GT keeps its own A
    if len(s["generated"]) != 1:
        raise ValueError("one generated row (one guidance) per sample is assumed by the bootstrap")
    stratum = {"moving": bool(np.median(e) >= metrics.STOPPED_MPS), "prefix": len(s["cond"]) > 0, "group": s["key"]}
    for gen, gen_a in zip(s["generated"], s["gen_a_hat"], strict=True):
        scorers["dit"].add(gen[:, sl], ref, a, e, a_hat=None if gen_a is None else np.asarray(gen_a)[sl], **extra)
        if points:
            pts["dit"].append(_point_counts(gen[:, sl], ref, a))
    return stratum


CONDITIONS = ("recon", "copy", "dit")


def _window_part(args: tuple[dict, tuple[int, ...], float, bool]) -> tuple[dict | None, dict, dict]:
    """Worker side of ``_score(workers > 1)``: one sample's window scored into fresh ``defer_sampling`` scorers."""
    sample, radii, sign, points = args
    part = {name: metrics.ConditionScorer(radii, sign, defer_sampling=True) for name in CONDITIONS}
    pts = {name: [] for name in CONDITIONS}
    return _add_window(sample, part, pts, points), part, pts


def _score(samples: list[dict], radii=(0, 2), points: bool = True, workers: int = 1) -> dict:
    """Score ``samples`` (with or without their dense rows; ``load_sample(rows=False)`` keeps memory bounded).

    ``workers > 1`` scores the samples in a process pool (each worker loads one sample's rows at a time) and merges
    the per-sample results in input order (``ConditionScorer.merge``): the output is identical to ``workers=1``.
    """
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        sign, fractions, calibration_clips = static_sign_calibration(samples, pool=pool, ahead=2 * workers)
        scorer_sign = 1.0 if sign is None else sign  # static fractions are dropped below when there is no evidence
        scorers = {name: metrics.ConditionScorer(radii, scorer_sign, seed=n) for n, name in enumerate(CONDITIONS)}
        pts = {name: [] for name in CONDITIONS}  # per-sample point-count dicts (joint / one-to-one / loose RB)
        if pool is None:
            strata = [stratum for s in samples if (stratum := _add_window(s, scorers, pts, points)) is not None]
        else:
            strata = []
            jobs = ((s, tuple(radii), scorer_sign, points) for s in samples)
            for stratum, part, part_pts in _in_order(_window_part, jobs, pool, 2 * workers):
                if stratum is None:
                    continue
                strata.append(stratum)
                for name in CONDITIONS:
                    scorers[name].merge(part[name])
                    pts[name].extend(part_pts[name])
    except BaseException:
        if pool is not None:  # do not wait for in-flight samples (one may be stuck): stop the workers now
            for process in list(getattr(pool, "_processes", {}).values()):  # no public API to terminate workers
                process.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    if pool is not None:
        pool.shutdown(wait=True)
    if not strata:
        # No window has SCORED_SCANS scans after its clean prefix: nothing is scored.
        return {"samples": len(samples), "scored_windows": 0, "keys": sorted({s["key"] for s in samples})}
    full = {name: sc.summary() for name, sc in scorers.items()}
    out = {name: {k: v for k, v in sm.items() if k != "per_window"} for name, sm in full.items()}
    out["bootstrap"] = bootstrap(full, strata)
    groups = [stratum["group"] for stratum in strata]
    for cond, rows in pts.items():
        if not rows:
            continue
        tot = {k: sum(r[k] for r in rows) for k in rows[0]}
        out[cond]["points"] = _point_summary(tot)
        out[cond]["points"]["ci95"] = point_bootstrap(rows, groups)  # None below MIN_BOOTSTRAP_CLIPS clips
        out[cond]["points"]["clusters"] = len(set(groups))
    if not all(s["ego_known"] for s in samples):
        for cond in ("recon", "copy", "dit"):
            for key in [k for k in out[cond] if k.startswith("static_fraction")]:
                del out[cond][key]
        out["bootstrap"] = {k: v for k, v in out["bootstrap"].items() if not k.endswith(("/moving", "/stopped"))}
        out["static_consistency"] = "unavailable: dumps carry no per-scan ego speed"
    elif sign is None:
        for cond in ("recon", "copy", "dit"):
            for key in [k for k in out[cond] if k.startswith("static_fraction")]:
                del out[cond][key]
        out["static_consistency"] = "unavailable: no moving real scans to calibrate the static-world sign"
    out["dit_skill"] = {
        f"occ_r{r}": metrics.dit_skill(
            out["dit"][f"occ_r{r}"]["f1"], out["copy"][f"occ_r{r}"]["f1"], out["recon"][f"occ_r{r}"]["f1"]
        )
        for r in radii
    }
    out["static_sign"] = {"sign": sign, "fractions": fractions, "clips": calibration_clips}
    out["samples"] = len(samples)
    out["keys"] = sorted({s["key"] for s in samples})
    return out


def _clusters(groups: list[str], members: np.ndarray) -> list[np.ndarray]:
    """Indices (within ``members``) of each clip's windows: the independent units a bootstrap resamples."""
    by_group: dict[str, list[int]] = {}
    for i in members:
        by_group.setdefault(groups[i], []).append(int(i))
    return [np.asarray(v) for v in by_group.values()]


def _resample(clusters: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One bootstrap draw: clips with replacement, each keeping all of its windows (draws, checkpoints)."""
    return np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))])


# Fewest distinct clips a bootstrap CI is reported for: below it, resampling a handful of clips gives intervals
# far too narrow (one clip: zero width) with no information on clip-to-clip variability.
MIN_BOOTSTRAP_CLIPS = 5


def point_bootstrap(rows: list[dict], groups: list[str], reps: int = 1000, seed: int = 1) -> dict | None:
    """95% CIs of the point-cloud F1s, resampling clips (``groups``) with all their windows; ``None`` with fewer than
    ``MIN_BOOTSTRAP_CLIPS`` distinct clips."""
    rng = np.random.default_rng(seed)
    clusters = _clusters(groups, np.arange(len(rows)))
    if len(clusters) < MIN_BOOTSTRAP_CLIPS:
        return None
    draws = []
    for _ in range(reps):
        idx = _resample(clusters, rng)
        sm = _point_summary({k: sum(rows[i][k] for i in idx) for k in rows[0]})
        draws.append(
            [sm["joint_r2_v0.3"]["f1"] or 0.0, sm["rb_loose_nn"]["f1"] or 0.0, sm["occ_one_to_one_r2"]["f1"] or 0.0]
        )
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return {
        "joint_f1": [float(lo[0]), float(hi[0])],
        "rb_loose_f1": [float(lo[1]), float(hi[1])],
        "occ_one_to_one_f1": [float(lo[2]), float(hi[2])],
    }


def _f1(rows: np.ndarray) -> float:
    f1 = metrics.f1_from_counts(*(float(v) for v in rows.sum(axis=0)))["f1"]
    return 0.0 if f1 is None else f1


def bootstrap(full: dict, strata: list[dict[str, bool]], reps: int = 2000, seed: int = 0) -> dict:
    """Clip-level (unpaired) bootstrap 95% CIs of F1_dit, F1_dit - F1_copy and dit_skill per radius, overall and per
    stratum (moving / stopped ego by median scored-scan speed; with / without a clean radar prefix).

    The resampled unit is the clip (``strata[i]["group"]``, the dump key) with all its windows, so repeated draws or
    checkpoints of one clip count once; a stratum needs at least ``MIN_BOOTSTRAP_CLIPS`` distinct clips."""
    rng = np.random.default_rng(seed)
    out: dict = {}
    clip_of = [s["group"] for s in strata]
    groups = {
        "all": np.ones(len(strata), bool),
        "moving": np.array([s["moving"] for s in strata], bool),
        "stopped": ~np.array([s["moving"] for s in strata], bool),
        "with_prefix": np.array([s["prefix"] for s in strata], bool),
        "no_prefix": ~np.array([s["prefix"] for s in strata], bool),
    }
    for radius_key in [k for k in full["dit"] if k.startswith("occ_r")]:
        r = radius_key.removeprefix("occ_")
        rows = {c: np.array([w[r] for w in full[c]["per_window"]], np.float64) for c in ("recon", "copy", "dit")}
        for g, mask in groups.items():
            idx_all = np.flatnonzero(mask)
            clusters = _clusters(clip_of, idx_all)
            if len(clusters) < MIN_BOOTSTRAP_CLIPS:
                continue

            def stat(idx):
                f = {c: _f1(rows[c][idx]) for c in rows}
                skill = metrics.dit_skill(f["dit"], f["copy"], f["recon"])
                return f["dit"], f["dit"] - f["copy"], np.nan if skill is None else skill

            point = stat(idx_all)
            draws = np.array([stat(_resample(clusters, rng)) for _ in range(reps)])
            lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
            out[f"{radius_key}/{g}"] = {
                "n": int(idx_all.size),
                "clusters": len(clusters),
                "f1_dit": [point[0], lo[0], hi[0]],
                "f1_dit_minus_copy": [point[1], lo[1], hi[1]],
                "dit_skill": [point[2], lo[2], hi[2]],
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-iter", type=int, default=0)
    p.add_argument("--max-iter", type=int, default=10**9)
    p.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="processes scoring samples in parallel (identical output; ~1.5 GB peak memory each); 1 = in this process",
    )
    p.add_argument(
        "--require-sensor-ego",
        action="store_true",
        help="fail instead of scoring a window at host time; the result records ego_require_sensor",
    )
    args = p.parse_args()
    result = {}
    for spec_ in args.runs:
        label, directory = spec_.split("=", 1)
        files = sorted(Path(directory).rglob("*_radar_kpi.npz"))
        samples = [
            s
            for s in (load_sample(f, rows=False) for f in files)
            if s is not None and args.min_iter <= s["iteration"] <= args.max_iter
        ]
        result[label] = {"files": len(files), "usable": len(samples)} | (
            score(samples, workers=args.workers, require_sensor_ego=args.require_sensor_ego) if samples else {}
        )
        print(label, len(files), "files,", len(samples), "usable", flush=True)
    args.out.write_text(json.dumps(result, indent=1, default=float))
    for label, r in result.items():
        if "dit" in r:
            print(
                f"{label}: skill r0={r['dit_skill']['occ_r0']} r2={r['dit_skill']['occ_r2']} F1(dit/copy/recon r2)="
                f"{r['dit']['occ_r2']['f1']}/{r['copy']['occ_r2']['f1']}/{r['recon']['occ_r2']['f1']} "
                f"pts={r['dit']['point_ratio_median']} W1={r['dit']['doppler_w1_true_a']} A_mae={r['dit'].get('a_hat_mae_mps')}"
            )


if __name__ == "__main__":
    main()

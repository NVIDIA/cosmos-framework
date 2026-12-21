# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sensor-noise-level radar point KPIs for one scan: the same function scores a tokenizer reconstruction and a DiT draw.

The primary DiT point-cloud metric is ``sn_k3_noel`` (:func:`score_scan_primary`): the sensor-noise matching below at
``k = 3`` on range, azimuth and wrap-aware Doppler with **no elevation gate** (no RCS / SNR gate either). Two real scans
0.05 s apart already differ by 3.0 deg mean elevation against the 1.0 deg practical sigma, so an elevation gate mostly
measures the sensor's own jitter; elevation, RCS and SNR are reported as ungated errors of the matched pairs instead,
with the point density per GT range band (0-30 / 30-60 / 60-120 / 120+ m).

The official Strict F1 gate (:data:`OFFICIAL_METRIC`) is ``sn_snrrange_sd``, "gate v2" (below). It replaced
``sn_osnr_sd`` ("O-SNR + sigma_D", "gate v1"), the official gate from 2026-11-02 until the switch; gate v1 stays
selectable by name (``metric="sn_osnr_sd"``) so that every number published under it stays reproducible. Both are
scored by the same entry points. ``sn_osnr_sd`` is the same one-to-one matcher, no elevation gate, with box half-widths
that follow the real radar's own scan-to-scan scatter for each real (GT) point:

* range ``4 q68(SNR)``, ``q68 = sqrt(0.125^2 + (0.62 * 10^(-(max(SNR, 10) - 12.5) / 20))^2)`` m: real-vs-real range
  repeatability is set by the point's SNR, not by its range (2.7 m at 12 dB down to 0.60 m at 30 dB);
* azimuth ``3 max(0.5 deg / cos(az), deg(0.2 m / r))``: the practical azimuth plus a 0.2 m near-field cross-range floor;
* wrap-aware Doppler ``4 sigma_D``,
  ``sigma_D^2 = s0^2 + (v sin(az) s_az)^2 + (v cos(az) s_v)^2 + (v |sin(az)| e / r)^2`` with ``v`` the scan's ego speed
  (fitted on static real points; 0.22 m/s at boresight).

It needs the real points' ``snr_db`` (:func:`points_from_cells` with ``snr_norm``) and the scan's ego speed as a scalar
``gt["ego_mps"]``; a missing input raises instead of falling back to a default. When the GT dict also carries
``gt["ego_vxy"]``, the sensor's own velocity ``(vx, vy)`` in its frame (at its mount: rig velocity plus yaw rate x lever
arm, mount yaw included), sigma_D uses it (:func:`sigma_doppler_fit_vec`): the fitted terms are the static point's
radial and tangential velocity, ``v cos(az)`` and ``v sin(az)`` for motion along the boresight, and
``vx cos az + vy sin az`` / ``-vx sin az + vy cos az`` in general. ``(v, 0)`` gives exactly the scalar form.

``sn_snrrange_sd`` (gate v2, official) is the same matcher and Doppler window with range and azimuth half-widths fitted to the real radar's scan-to-scan
repeatability on SNR AND range (offline experiment: static points of 383 held-out clips, best next-scan partner; notes in
the radar team's experiment-kpis research/gate_revision_combined/GATE-REVISION-COMBINED.md, which also holds the coverage
numbers below). ``u = 10^(-(clip(SNR, 10, 40) - 12.5) / 20)``, ``R = max(r, 1 m)``:

* range ``K_r sqrt(q68(SNR) hypot(a, b u^g))``: halfway (in log space) between the ``sn_osnr_sd`` law and the fitted SNR law,
  which is steeper (``g`` 1.41). The fit's weak range term (``R^-0.1``) is left out: it widened near points and narrowed far ones,
  which raised chance matches without improving per-range coverage;
* azimuth ``max(K_az b u^(g/2) / cos(az) hypot((R / 50)^(-p), r1 / R), 3 deg(0.2 m / r))``: the SNR + range fit with half its SNR
  slope, never narrower than ``sn_osnr_sd``'s 0.2 m near-field cross-range floor;
* ``K_r`` / ``K_az`` keep the pooled real-vs-real coverage of ``sn_osnr_sd`` (range 94.9 %, azimuth 95.3 %). Per-SNR-bin coverage
  moves closer to 95 % (mean distance 1.67 -> 0.95 pt range, 1.40 -> 0.71 pt azimuth); per range bin azimuth improves
  (0.94 -> 0.53 pt) and range stays close (0.50 -> 0.70 pt).

Every gate stays selectable by name. The default of :func:`score_scan_primary` stays ``sn_k3_noel`` (its key names feed
the older DiT sensor KPI tools); the official-gate scorers (``calibration``, the DiT headline counts, RadarBench)
select :data:`OFFICIAL_METRIC` explicitly.

Three further F1 families on decoded point clouds (metric space), computed side by side by :func:`score_scan`:

1. **Sensor-noise F1** (``sn*``). One-to-one matching (maximum cardinality, then minimum cost; exact Hungarian per
   connected component of the feasibility graph) with polar gates at ``k`` sigma of the ARS 620 measurement noise::

       |dr| <= k s_r,  |daz| <= k s_az,  |del| <= k s_el,  |wrap(dv, A)| <= k s_v   (optional |drcs| <= k s_rcs)

   ``wrap(dv, A)`` is the shortest difference modulo the GT scan's Doppler ambiguity ``A``. The cost of a feasible pair
   is the sum of ``(d / gate) ** 2`` over the gated attributes. Tokenizer headline: practical sigma, ``k = 2`` (``sn``);
   ``k = 3`` with the elevation gate (``sn_k3``) is the previous DiT success metric, kept as a secondary output. Points with an undefined Doppler phase never pass a Doppler gate.
2. **Strict joint F1** (``strict``). One-to-one maximum bipartite matching of occupied grid cells within
   ``+-strict_radius`` cells in range and azimuth and ``|wrap(dv, A)| <= 0.3`` m/s. Radius 0 is the tokenizer table's
   exact-cell joint F1; radius 2 is the real-DiT scorer's joint F1. ``strict_mae_elevation_deg`` is the elevation error over these
   joint matches at every radius.
3. **Loose detection F1** (``rb_loose``), kept only for comparability with Radar Bench numbers. A reference point is
   recalled (and a prediction is precise) when *any* point of the other set is feasible under the ARS 620 adaptive
   gates on Cartesian BEV distance, RCS and plain (not wrap-aware) Doppler difference, with strict ``<``: spatial
   ``1 + 3 sqrt(0.15^2 + (R sigma_az(az))^2)`` m, RCS ``3 (2.8 + 0.06 max(rcs, 0))`` dBsm, Doppler
   ``1 + 2 min(0.15 + 0.15 |v|, 3.5)`` m/s, all per reference point and evaluated in float32 as Radar Bench does.
   This is an independent implementation of that rule (no Radar Bench code is imported or copied).

Matched errors: on the position-only sensor matching (range + azimuth gates) every pair contributes ``|dr|``, ``|daz|``,
``|del|``, ``|wrap dv|`` and ``|drcs|``, so those errors are not truncated by their own gates.

Counts are additive: :func:`score_scan` returns a flat dict of sums; add them over scans / clips / drives with
:func:`sum_counts`, then :func:`summarize`. Sigma derivation (datasheet and practical models): experiment notes
``sensor-kpi/REPORT.md`` section 2.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree

# ---- grid geometry and normalisation (radar_tokenizer.grid and data/constants/normalization.json) ----------------------
RANGE_BINS, AZIMUTH_COLS = 1024, 1024
RANGE_CELL_M = 0.25
AZIMUTH_MAX_DEG = 60.0
AZIMUTH_CELL_DEG = 2 * AZIMUTH_MAX_DEG / AZIMUTH_COLS
_NORM = {"elevation": (-20.0, 0.0, 20.0), "snr": (10.0, 15.5, 50.0), "rcs": (-50.0, -7.6, 50.0)}

# ---- ARS 620 one-sigma measurement noise --------------------------------------------------------------------------------
# Datasheet (Continental ARS620JR14 TPS V1.0, Table 4, Mode 3; "accuracy" read as 1 sigma). RCS is not specified there:
# empirical scan-to-scan repeatability.
DATASHEET_MODE3 = {
    "range_near_m": 0.05,
    "range_10m_m": 0.08,
    "range_max_m": 0.20,
    "range_max_at_m": 250.0,
    "speed_0_mps": 0.033,
    "speed_max_mps": 0.086,
    "azimuth_deg": 0.13,
    "azimuth_spec_at_deg": 20.0,
    "elevation_deg": 1.0,
    "rcs_dbsm_empirical": 0.9,
}
# Headline (practical) sigma: datasheet range, 0.5 deg / cos(az) azimuth, 0.1 m/s Doppler, 1.0 deg elevation.
PRACTICAL = {"azimuth_boresight_deg": 0.5, "doppler_mps": 0.1, "elevation_deg": 1.0}
SIGMA_CONST = {"range_m": 0.10, "azimuth_deg": 0.14, "elevation_deg": 1.4, "doppler_mps": 0.04, "rcs_dbsm": 0.9}
K_HEADLINE = 2.0
STRICT_DOPPLER_MPS = 0.3
ERR_ATTRS = ("range_m", "azimuth_deg", "elevation_deg", "doppler_mps", "rcs_dbsm")

# ---- loose (Radar-Bench-comparable) gates -------------------------------------------------------------------------------
LOOSE_SIGMA_RANGE_M = 0.15
LOOSE_AZ_BREAKPOINTS_DEG = (0.0, 15.0, 50.0, 60.0)
LOOSE_AZ_SIGMA_DEG = (0.1, 0.1, 0.2, 0.5)
LOOSE_SPATIAL_BASE_M, LOOSE_SPATIAL_K = 1.0, 3.0
LOOSE_RCS_BASE_DB, LOOSE_RCS_SLOPE, LOOSE_RCS_K = 2.8, 0.06, 3.0
LOOSE_DOPPLER_BASE_MPS, LOOSE_DOPPLER_SIGMA0, LOOSE_DOPPLER_SLOPE, LOOSE_DOPPLER_MAX, LOOSE_DOPPLER_K = (
    1.0,
    0.15,
    0.15,
    3.5,
    2.0,
)


def denorm(y: np.ndarray, name: str) -> np.ndarray:
    """Normalised channel value -> physical unit (piecewise linear around the channel's midpoint)."""
    lo, mid, hi = _NORM[name]
    y = np.asarray(y, np.float64)
    return np.where(y < 0.0, mid + y * (mid - lo), mid + y * (hi - mid))


def cell_centres() -> tuple[np.ndarray, np.ndarray]:
    """Range (m) and azimuth (deg) of every row / column centre; azimuth decreases with the column index."""
    rng = (np.arange(RANGE_BINS) + 0.5) * RANGE_CELL_M
    az = AZIMUTH_MAX_DEG - (np.arange(AZIMUTH_COLS) + 0.5) * AZIMUTH_CELL_DEG
    return rng, az


def sigma_datasheet(gt: dict) -> dict[str, np.ndarray]:
    """Per-GT-point 1-sigma of every attribute (ARS 620 Mode 3 datasheet) from the GT range and azimuth."""
    d = DATASHEET_MODE3
    r = np.asarray(gt["range_m"], np.float64)
    az = np.abs(np.asarray(gt["azimuth_deg"], np.float64))
    s_r = np.where(
        r < 10.0,
        d["range_near_m"],
        d["range_10m_m"]
        + (d["range_max_m"] - d["range_10m_m"]) * np.clip((r - 10.0) / (d["range_max_at_m"] - 10.0), 0, 1),
    )
    s_v = d["speed_0_mps"] + (d["speed_max_mps"] - d["speed_0_mps"]) * np.clip(r / d["range_max_at_m"], 0, 1)
    s_az = d["azimuth_deg"] * np.maximum(
        1.0, np.cos(np.deg2rad(d["azimuth_spec_at_deg"])) / np.cos(np.deg2rad(np.minimum(az, 89.0)))
    )
    one = np.ones_like(r)
    return {
        "range_m": s_r,
        "azimuth_deg": s_az,
        "elevation_deg": d["elevation_deg"] * one,
        "doppler_mps": s_v,
        "rcs_dbsm": d["rcs_dbsm_empirical"] * one,
    }


def sigma_practical(gt: dict) -> dict[str, np.ndarray]:
    """Per-GT-point practical 1-sigma (headline)."""
    s = sigma_datasheet(gt)
    az = np.abs(np.asarray(gt["azimuth_deg"], np.float64))
    one = np.ones_like(az)
    s["azimuth_deg"] = PRACTICAL["azimuth_boresight_deg"] / np.cos(np.deg2rad(np.minimum(az, 89.0)))
    s["doppler_mps"] = PRACTICAL["doppler_mps"] * one
    s["elevation_deg"] = PRACTICAL["elevation_deg"] * one
    return s


def sigma_const(gt: dict) -> dict[str, np.ndarray]:
    one = np.ones(len(gt["range_m"]))
    return {k: v * one for k, v in SIGMA_CONST.items()}


# ---- Strict F1 gate v1, "O-SNR + sigma_D" (sn_osnr_sd): official from 2026-11-02 until gate v2 -----------------------
# Constants from the gate bake-off (experiment notes research/gate_sigma/OPTIMAL-GATE.md section 6; range q68 fit
# section 7; Doppler sigma_D fit on static real points, doppler-model.json "fits.static").
# These are HALF-WIDTHS, used with Gates(k=1).
OSNR_SD = {
    "range_k": 4.0,
    "q68_floor_m": 0.125,
    "q68_snr_m": 0.62,
    "snr_ref_db": 12.5,
    "snr_min_db": 10.0,
    "az_k": 3.0,
    "az_boresight_deg": 0.5,
    "lateral_floor_m": 0.2,
    "lateral_r_min_m": 0.1,
    "doppler_k": 4.0,
    # sigma_D fit: s0 (m/s), s_az (rad), s_v (unitless), e (m)
    "sd_params": (0.05439084615559693, 0.008289707375449248, 0.002615084930671584, 0.11417824646105192),
    "sd_r_min_m": 1.0,
}


def q68_range_snr(snr_db: np.ndarray) -> np.ndarray:
    """68th-percentile real-vs-real range repeatability (m) of a point with this SNR (dB; clamped below at 10 dB)."""
    o = OSNR_SD
    snr = np.maximum(np.asarray(snr_db, np.float64), o["snr_min_db"])
    return np.sqrt(o["q68_floor_m"] ** 2 + (o["q68_snr_m"] * 10 ** (-(snr - o["snr_ref_db"]) / 20)) ** 2)


def sigma_doppler_fit(range_m: np.ndarray, azimuth_deg: np.ndarray, ego_mps: float) -> np.ndarray:
    """Fitted 1-sigma (m/s) of a static point's radial velocity at this range / azimuth, ego moving at ``ego_mps``."""
    s0, s_az, s_v, e = OSNR_SD["sd_params"]
    az = np.deg2rad(np.asarray(azimuth_deg, np.float64))
    r = np.maximum(np.asarray(range_m, np.float64), OSNR_SD["sd_r_min_m"])
    sin, cos = np.sin(az), np.cos(az)
    v = ego_mps
    return np.sqrt(s0**2 + (v * sin * s_az) ** 2 + (v * cos * s_v) ** 2 + (v * np.abs(sin) * e / r) ** 2)


def sigma_doppler_fit_vec(range_m: np.ndarray, azimuth_deg: np.ndarray, vx: float, vy: float) -> np.ndarray:
    """:func:`sigma_doppler_fit` for a sensor moving with velocity ``(vx, vy)`` in its own frame (m/s).

    The fit's speed terms are a static point's radial velocity (``v cos(az)`` for motion along the boresight) and its
    tangential, azimuth-sensitive velocity (``v sin(az)``). For a general sensor velocity they are
    ``v_r = vx cos az + vy sin az`` and ``v_t = -vx sin az + vy cos az``; ``(v, 0)`` gives exactly
    :func:`sigma_doppler_fit` (only the magnitude of ``v_t`` enters).
    """
    s0, s_az, s_v, e = OSNR_SD["sd_params"]
    az = np.deg2rad(np.asarray(azimuth_deg, np.float64))
    r = np.maximum(np.asarray(range_m, np.float64), OSNR_SD["sd_r_min_m"])
    sin, cos = np.sin(az), np.cos(az)
    v_r, v_t = vx * cos + vy * sin, -vx * sin + vy * cos
    return np.sqrt(s0**2 + (v_t * s_az) ** 2 + (v_r * s_v) ** 2 + (np.abs(v_t) * e / r) ** 2)


def halfwidths_osnr_sd(gt: dict) -> dict[str, np.ndarray]:
    """Per-GT-point match half-widths of the ``sn_osnr_sd`` gate (not sigmas: use with ``Gates(k=1)``).

    Needs ``gt["snr_db"]`` (per point) and ``gt["ego_mps"]`` (the scan's ego speed, scalar); raises ``KeyError``
    without them. Optional ``gt["ego_vxy"]``: the sensor's own velocity ``(vx, vy)`` in its frame; when present the
    Doppler half-width uses it (:func:`sigma_doppler_fit_vec`) instead of reading ``ego_mps`` as motion along the
    boresight.
    Elevation / RCS entries are the practical ones so that the model has every attribute; this gate does not use them.
    """
    if "snr_db" not in gt or "ego_mps" not in gt:
        raise KeyError("sn_osnr_sd needs the real points' 'snr_db' and the scan's 'ego_mps' in the GT point dict")
    o = OSNR_SD
    r = np.asarray(gt["range_m"], np.float64)
    az = np.asarray(gt["azimuth_deg"], np.float64)
    one = np.ones_like(r)
    s_az = np.maximum(
        o["az_boresight_deg"] / np.cos(np.deg2rad(np.minimum(np.abs(az), 89.0))),
        np.rad2deg(o["lateral_floor_m"] / np.maximum(r, o["lateral_r_min_m"])),
    )
    vxy = gt.get("ego_vxy")
    if vxy is None:
        ego = float(gt["ego_mps"])
        if not np.isfinite(ego):
            raise ValueError(f"gt['ego_mps'] must be finite, got {ego}")
        sigma_d = sigma_doppler_fit(r, az, ego)
    else:
        v = np.asarray(vxy, np.float64).reshape(-1)
        if v.size < 2:
            raise ValueError(f"gt['ego_vxy'] needs the sensor velocity (vx, vy), got {v.size} value(s)")
        vx, vy = float(v[0]), float(v[1])
        if not (np.isfinite(vx) and np.isfinite(vy)):
            raise ValueError(f"gt['ego_vxy'] must be finite, got ({vx}, {vy})")
        sigma_d = sigma_doppler_fit_vec(r, az, vx, vy)
    return {
        "range_m": o["range_k"] * q68_range_snr(gt["snr_db"]),
        "azimuth_deg": o["az_k"] * s_az,
        "doppler_mps": o["doppler_k"] * sigma_d * one,
        "elevation_deg": PRACTICAL["elevation_deg"] * one,
        "rcs_dbsm": DATASHEET_MODE3["rcs_dbsm_empirical"] * one,
    }


# ---- gate "SNR + range fitted widths + sigma_D" (sn_snrrange_sd), 2026-11-14 ---------------------------------------------
# Fits on the real-vs-real static next-scan partners of the 383 held-out clips (experiment notes
# research/gate_revision_combined/: fit_range_law.py "snr_rng", fit_az_snr.py "azsnr_r", fit_gate_v2.py for the coverage scales).
SNRRANGE_SD = {
    "snr_min_db": 10.0,
    "snr_max_db": 40.0,
    "snr_ref_db": 12.5,
    "r_ref_m": 50.0,
    "r_min_m": 1.0,
    # range: SNR part sqrt(a^2 + (b u^g)^2) (m) of the SNR + range q68 fit; the gate uses it halfway to sn_osnr_sd's q68 law
    "range_a_m": 0.12396144472753651,
    "range_b_m": 0.9885620596735264,
    "range_g": 1.4087197801757922,
    "range_k": 3.4895912850758646,
    # azimuth: q68 law b u^g / cos(az) hypot((R / 50)^(-p), r1 / R) (deg); the gate uses half of g
    "az_b_deg": 0.7093997236533937,
    "az_g": 0.5322200802767985,
    "az_p": 0.2571602935574678,
    "az_r1_m": 11.160448485633427,
    "az_k": 2.5787933332696307,
}


def _snr_u(snr_db: np.ndarray) -> np.ndarray:
    o = SNRRANGE_SD
    snr = np.clip(np.asarray(snr_db, np.float64), o["snr_min_db"], o["snr_max_db"])
    return 10 ** (-(snr - o["snr_ref_db"]) / 20)


def halfwidths_snrrange_sd(gt: dict) -> dict[str, np.ndarray]:
    """Per-GT-point half-widths of ``sn_snrrange_sd`` (module docstring; use with ``Gates(k=1)``).

    Doppler and the elevation / RCS entries are those of :func:`halfwidths_osnr_sd`. Needs ``gt["snr_db"]`` and
    ``gt["ego_mps"]``; raises ``KeyError`` without them. As in ``sn_osnr_sd``, the q68 term clamps SNR only below 10 dB,
    while ``u`` clips SNR to 10-40 dB.
    """
    if "snr_db" not in gt or "ego_mps" not in gt:
        raise KeyError("sn_snrrange_sd needs the real points' 'snr_db' and the scan's 'ego_mps' in the GT point dict")
    half = halfwidths_osnr_sd(gt)
    o = SNRRANGE_SD
    u = _snr_u(gt["snr_db"])
    r = np.asarray(gt["range_m"], np.float64)
    rr = np.maximum(r, o["r_min_m"])
    az = np.asarray(gt["azimuth_deg"], np.float64)
    snr_part = np.sqrt(q68_range_snr(gt["snr_db"]) * np.hypot(o["range_a_m"], o["range_b_m"] * u ** o["range_g"]))
    half["range_m"] = o["range_k"] * snr_part
    az_law = (
        o["az_b_deg"]
        * u ** (o["az_g"] / 2)
        / np.cos(np.deg2rad(np.minimum(np.abs(az), 89.0)))
        * np.hypot((rr / o["r_ref_m"]) ** (-o["az_p"]), o["az_r1_m"] / rr)
    )
    floor = OSNR_SD["az_k"] * np.rad2deg(OSNR_SD["lateral_floor_m"] / np.maximum(r, OSNR_SD["lateral_r_min_m"]))
    half["azimuth_deg"] = np.maximum(o["az_k"] * az_law, floor)
    return half


SIGMA_MODELS = {
    "practical": sigma_practical,
    "datasheet": sigma_datasheet,
    "const": sigma_const,
    "osnr_sd_halfwidths": halfwidths_osnr_sd,
    "snrrange_sd_halfwidths": halfwidths_snrrange_sd,
}


@dataclass(frozen=True)
class Gates:
    """``k``-sigma gates; ``model`` picks the sigma model (``practical`` = headline)."""

    k: float = K_HEADLINE
    model: str = "practical"
    elevation: bool = True
    doppler: bool = True
    rcs: bool = False

    def per_gt(self, gt: dict) -> dict[str, np.ndarray]:
        s = SIGMA_MODELS[self.model](gt)
        keep = {"range_m", "azimuth_deg"}
        keep |= {"elevation_deg"} if self.elevation else set()
        keep |= {"doppler_mps"} if self.doppler else set()
        keep |= {"rcs_dbsm"} if self.rcs else set()
        return {a: self.k * v for a, v in s.items() if a in keep}


# Headline and ablations; the key is the count prefix.
SENSOR_VARIANTS = {
    "sn": Gates(),  # headline: practical sigma, range + azimuth + elevation + Doppler, 2 sigma
    "sn_k3": Gates(k=3.0),  # the same at 3 sigma (DiT success rule)
    "sn_pos": Gates(elevation=False, doppler=False),  # range + azimuth only (the matching used for matched errors)
    "sn_posel": Gates(doppler=False),
    "sn_posdop": Gates(elevation=False),
    "sn_rcs": Gates(rcs=True),
    "sn_ds2": Gates(k=2.0, model="datasheet"),
    "sn_ds3": Gates(k=3.0, model="datasheet"),
}


def wrap(d: np.ndarray, a: float | np.ndarray) -> np.ndarray:
    """Shortest difference modulo ``a``, in ``[-a/2, a/2)``."""
    return np.mod(d + np.asarray(a) / 2.0, a) - np.asarray(a) / 2.0


def points_from_cells(
    row: np.ndarray,
    col: np.ndarray,
    elevation_norm: np.ndarray,
    rcs_norm: np.ndarray,
    sin: np.ndarray,
    cos: np.ndarray,
    ambiguity: float,
    snr_norm: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Decoded grid cells of one scan -> metric point cloud.

    Range / azimuth at the cell centre; elevation / RCS (and SNR, when ``snr_norm`` is given) from their channels;
    radial velocity wrapped into ``[-A/2, A/2)`` from the phase (NaN where the phase is undefined, ``|(sin, cos)| <= 1e-6``).
    """
    rng, az = cell_centres()
    row = np.asarray(row, np.int64)
    col = np.asarray(col, np.int64)
    sin = np.asarray(sin, np.float64)
    cos = np.asarray(cos, np.float64)
    v = np.arctan2(sin, cos) / np.pi * (ambiguity / 2.0)
    v = np.where(np.hypot(sin, cos) > 1e-6, v, np.nan)
    out = {
        "row": row,
        "col": col,
        "range_m": rng[row],
        "azimuth_deg": az[col],
        "elevation_deg": denorm(elevation_norm, "elevation"),
        "rcs_dbsm": denorm(rcs_norm, "rcs"),
        "doppler_mps": v,
    }
    if snr_norm is not None:
        out["snr_db"] = denorm(snr_norm, "snr")
    return out


def _xyz(p: dict) -> np.ndarray:
    r, az, el = p["range_m"], np.deg2rad(p["azimuth_deg"]), np.deg2rad(p["elevation_deg"])
    return np.c_[r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)]


def _candidates(pred: dict, gt: dict, g_r: float, g_az: float) -> tuple[np.ndarray, np.ndarray]:
    """All ``(gt i, pred j)`` with ``|dr| <= g_r`` and ``|daz| <= g_az`` (the largest gates in use)."""
    tree = cKDTree(np.c_[pred["range_m"] / g_r, pred["azimuth_deg"] / g_az])
    lists = tree.query_ball_point(np.c_[gt["range_m"] / g_r, gt["azimuth_deg"] / g_az], r=1.0 + 1e-9, p=np.inf)
    i = np.repeat(np.arange(len(lists)), [len(x) for x in lists])
    j = np.fromiter((v for x in lists for v in x), dtype=np.int64, count=i.size)
    return i, j


def _deltas(pred: dict, gt: dict, i: np.ndarray, j: np.ndarray, ambiguity: float) -> dict[str, np.ndarray]:
    d = {k: pred[k][j] - gt[k][i] for k in ("range_m", "azimuth_deg", "elevation_deg", "rcs_dbsm")}
    d["doppler_mps"] = wrap(pred["doppler_mps"][j] - gt["doppler_mps"][i], ambiguity)
    return d


def match_min_cost(
    n_gt: int, n_pred: int, i: np.ndarray, j: np.ndarray, cost: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact maximum-cardinality, then minimum-cost one-to-one matching on a sparse feasible edge list.

    Solved per connected component of the bipartite feasibility graph by Hungarian assignment with infeasible = BIG
    (BIG exceeds any sum of feasible costs, so cardinality is maximised first). Returns the matched (gt, pred) indices.
    """
    if i.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    n = n_gt + n_pred
    adj = coo_matrix((np.ones(i.size), (i, n_gt + j)), shape=(n, n)).tocsr()
    _, lab = connected_components(adj, directed=False)
    comp = lab[i]
    order = np.argsort(comp, kind="stable")
    bounds = np.flatnonzero(np.diff(comp[order])) + 1
    gi_out, pj_out = [], []
    for e in np.split(order, bounds):
        if e.size == 1:
            gi_out.append(i[e])
            pj_out.append(j[e])
            continue
        ug, ig = np.unique(i[e], return_inverse=True)
        up, jp = np.unique(j[e], return_inverse=True)
        big = 1e3 * (float(cost[e].sum()) + 1.0) + 1e6
        m = np.full((ug.size, up.size), big)
        np.minimum.at(m, (ig, jp), cost[e])
        r, c = linear_sum_assignment(m)
        ok = m[r, c] < big
        gi_out.append(ug[r[ok]])
        pj_out.append(up[c[ok]])
    return np.concatenate(gi_out), np.concatenate(pj_out)


def sensor_match(
    pred: dict, gt: dict, ambiguity: float, gates: Gates, cand: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one sensor-noise matching among the candidate pairs ``cand`` (a superset of the feasible pairs)."""
    i, j = cand
    per_gt = gates.per_gt(gt)
    d = _deltas(pred, gt, i, j, ambiguity)
    ok = np.ones(i.size, bool)
    cost = np.zeros(i.size)
    for attr, gate in per_gt.items():
        g = gate[i]
        with np.errstate(invalid="ignore"):
            ok &= np.abs(d[attr]) <= g + 1e-9  # NaN (undefined Doppler phase) -> False
        cost = cost + np.nan_to_num(d[attr] / g) ** 2
    return match_min_cost(len(gt["range_m"]), len(pred["range_m"]), i[ok], j[ok], cost[ok])


def strict_match(pred: dict, gt: dict, ambiguity: float, radius: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Joint cell matching: +-``radius`` cells and ``|wrap dv| <= 0.3`` m/s, maximum bipartite matching.

    Returns the match count and the matched ``(gt, pred)`` indices: the joint matches only, at every radius.
    """
    key_g = gt["row"] * AZIMUTH_COLS + gt["col"]
    key_p = pred["row"] * AZIMUTH_COLS + pred["col"]
    if radius == 0 and np.unique(key_g).size == key_g.size and np.unique(key_p).size == key_p.size:
        _, ig, jp = np.intersect1d(key_g, key_p, assume_unique=True, return_indices=True)
        dv = wrap(pred["doppler_mps"][jp] - gt["doppler_mps"][ig], ambiguity)
        with np.errstate(invalid="ignore"):
            hit = np.abs(dv) <= STRICT_DOPPLER_MPS
        return int(hit.sum()), ig[hit], jp[hit]
    tree = cKDTree(np.c_[pred["row"], pred["col"]])
    lists = tree.query_ball_point(np.c_[gt["row"], gt["col"]], r=radius, p=np.inf)
    i = np.repeat(np.arange(len(lists)), [len(x) for x in lists])
    j = np.fromiter((v for x in lists for v in x), dtype=np.int64, count=i.size)
    dv = wrap(pred["doppler_mps"][j] - gt["doppler_mps"][i], ambiguity)
    with np.errstate(invalid="ignore"):
        keep = np.abs(dv) <= STRICT_DOPPLER_MPS
    if not keep.any():
        return 0, np.zeros(0, np.int64), np.zeros(0, np.int64)
    mat = csr_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(len(gt["row"]), len(pred["row"])))
    m = maximum_bipartite_matching(mat, perm_type="column")
    gi = np.flatnonzero(m >= 0)
    return int(gi.size), gi, m[gi]


def loose_gates(gt_cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-reference loose gates ``(spatial m, RCS dBsm, Doppler m/s)`` from a float32 ``[N, 5]`` (x, y, z, rcs, v)."""
    x, y = gt_cloud[:, 0], gt_cloud[:, 1]
    range_m = np.sqrt(x**2 + y**2)
    abs_az_deg = np.abs(np.degrees(np.arctan2(y, x)))
    sigma_az_rad = np.radians(np.interp(abs_az_deg, LOOSE_AZ_BREAKPOINTS_DEG, LOOSE_AZ_SIGMA_DEG))
    sigma_pos = np.sqrt(LOOSE_SIGMA_RANGE_M**2 + (range_m * sigma_az_rad) ** 2)
    spatial = (LOOSE_SPATIAL_BASE_M + LOOSE_SPATIAL_K * sigma_pos).astype(np.float32)
    rcs = (LOOSE_RCS_K * (LOOSE_RCS_BASE_DB + LOOSE_RCS_SLOPE * np.maximum(gt_cloud[:, 3], 0.0))).astype(np.float32)
    sigma_v = np.minimum(LOOSE_DOPPLER_SIGMA0 + LOOSE_DOPPLER_SLOPE * np.abs(gt_cloud[:, 4]), LOOSE_DOPPLER_MAX)
    doppler = (LOOSE_DOPPLER_BASE_MPS + LOOSE_DOPPLER_K * sigma_v).astype(np.float32)
    return spatial, rcs, doppler


def loose_counts(pred: dict, gt: dict) -> tuple[int, int]:
    """``(recalled references, precise predictions)``: points with any feasible partner under the loose gates.

    Feasible: Cartesian BEV distance, ``|drcs|`` and plain ``|dv|`` all strictly below the reference's gates, every
    quantity in float32. A NaN velocity is never feasible.
    """
    g = np.c_[_xyz(gt), gt["rcs_dbsm"], gt["doppler_mps"]].astype(np.float32)
    p = np.c_[_xyz(pred), pred["rcs_dbsm"], pred["doppler_mps"]].astype(np.float32)
    spatial_gate, rcs_gate, doppler_gate = loose_gates(g)
    dx = p[:, 0][:, None] - g[:, 0][None, :]
    dy = p[:, 1][:, None] - g[:, 1][None, :]
    distance = np.sqrt(dx * dx + dy * dy, dtype=np.float32)
    feasible = distance < spatial_gate[None, :]
    for column, gate in ((3, rcs_gate), (4, doppler_gate)):
        delta = p[:, column][:, None] - g[:, column][None, :]
        with np.errstate(invalid="ignore"):
            feasible &= np.sqrt(delta * delta, dtype=np.float32) < gate[None, :]
    return int(feasible.any(axis=0).sum()), int(feasible.any(axis=1).sum())


def score_scan(pred: dict, gt: dict, ambiguity: float, *, strict_radius: int = 0) -> dict[str, float]:
    """Additive counts for one scan. ``pred``, ``gt``: :func:`points_from_cells` dicts; ``ambiguity``: the GT scan's A."""
    n_g, n_p = len(gt["range_m"]), len(pred["range_m"])
    c: dict[str, float] = {"n_gt": n_g, "n_pred": n_p, "scans": 1}
    if n_g == 0 or n_p == 0:  # one side empty: nothing matches
        return c
    gmax = [g.per_gt(gt) for g in SENSOR_VARIANTS.values()]
    cand = _candidates(
        pred,
        gt,
        max(float(x["range_m"].max()) for x in gmax),
        max(float(x["azimuth_deg"].max()) for x in gmax),
    )  # superset shared by every variant
    for name, gates in SENSOR_VARIANTS.items():
        gi, pj = sensor_match(pred, gt, ambiguity, gates, cand)
        c[f"{name}_tp"] = gi.size
        if name in ("sn", "sn_pos"):
            d = _deltas(pred, gt, gi, pj, ambiguity)
            for attr in ERR_ATTRS:
                v = np.abs(d[attr])
                v = v[np.isfinite(v)]
                c[f"{name}_err_{attr}_sum"] = float(v.sum())
                c[f"{name}_err_{attr}_n"] = v.size
            if name == "sn_pos":
                c["sn_pos_err_elevation_deg_sumsq"] = float(np.sum(d["elevation_deg"] ** 2))
                el = np.abs(d["elevation_deg"])
                for t in (1.0, 2.0, 3.0):
                    c[f"sn_pos_el_within_{t}"] = int((el <= t).sum())
    tp, ig, jp = strict_match(pred, gt, ambiguity, strict_radius)
    c["strict_tp"] = tp
    if ig.size:  # elevation error on the strict joint matches (cell and Doppler), the same population at every radius
        e = np.abs(pred["elevation_deg"][jp] - gt["elevation_deg"][ig])
        c["strict_el_err_sum"] = float(e.sum())
        c["strict_el_err_n"] = int(e.size)
    c["rb_gt_hit"], c["rb_pred_hit"] = loose_counts(pred, gt)
    return c


def sum_counts(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        for k, v in r.items():
            out[k] = out.get(k, 0) + v
    return out


def _prf(tp_pred: float, tp_gt: float, n_pred: float, n_gt: float) -> tuple[float | None, ...]:
    p = tp_pred / n_pred if n_pred else None
    r = tp_gt / n_gt if n_gt else None
    f = None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))
    return p, r, f


def summarize(c: dict[str, float]) -> dict[str, float | None]:
    """Precision / recall / F1 of every family, matched-error MAEs and the point count ratio from summed counts."""

    def g(k: str) -> float:
        return c.get(k, 0)

    out: dict[str, float | None] = {
        "n_gt": g("n_gt"),
        "n_pred": g("n_pred"),
        "scans": g("scans"),
        "count_ratio": g("n_pred") / g("n_gt") if g("n_gt") else None,
    }
    p, r, f = _prf(g("rb_pred_hit"), g("rb_gt_hit"), g("n_pred"), g("n_gt"))
    out |= {"rb_loose_precision": p, "rb_loose_recall": r, "rb_loose_f1": f}
    for name in SENSOR_VARIANTS:
        p, r, f = _prf(g(f"{name}_tp"), g(f"{name}_tp"), g("n_pred"), g("n_gt"))
        out |= {f"{name}_precision": p, f"{name}_recall": r, f"{name}_f1": f}
    p, r, f = _prf(g("strict_tp"), g("strict_tp"), g("n_pred"), g("n_gt"))
    out |= {"strict_precision": p, "strict_recall": r, "strict_f1": f}
    for name in ("sn", "sn_pos"):
        for attr in ERR_ATTRS:
            n = g(f"{name}_err_{attr}_n")
            out[f"{name}_mae_{attr}"] = g(f"{name}_err_{attr}_sum") / n if n else None
    n = g("sn_pos_err_elevation_deg_n")
    out["sn_pos_rmse_elevation_deg"] = float(np.sqrt(g("sn_pos_err_elevation_deg_sumsq") / n)) if n else None
    for t in (1.0, 2.0, 3.0):
        out[f"sn_pos_el_within_{t}"] = g(f"sn_pos_el_within_{t}") / n if n else None
    n = g("strict_el_err_n")
    out["strict_mae_elevation_deg"] = g("strict_el_err_sum") / n if n else None
    return out


# ---- primary DiT point-cloud metric: sn_k3_noel ---------------------------------------------------------------------------
# Kept out of SENSOR_VARIANTS so that score_scan's keys and its shared candidate superset stay exactly as they were.
PRIMARY = "sn_k3_noel"
PRIMARY_GATES = Gates(k=3.0, elevation=False)  # practical sigma: range, azimuth, wrap-aware Doppler; no elevation gate
# Strict F1 gate v1 ("O-SNR + sigma_D", module docstring): the official gate from 2026-11-02 until gate v2. Kept by name
# (metric=OSNR_SD_METRIC) so that numbers published under it stay reproducible.
OSNR_SD_METRIC = "sn_osnr_sd"
OSNR_SD_GATES = Gates(k=1.0, elevation=False, model="osnr_sd_halfwidths")  # the model returns half-widths, hence k = 1
# Strict F1 gate v2: range and azimuth widths fitted on SNR + range (module docstring); the official gate.
SNRRANGE_SD_METRIC = "sn_snrrange_sd"
SNRRANGE_SD_GATES = Gates(k=1.0, elevation=False, model="snrrange_sd_halfwidths")
OFFICIAL_METRIC = SNRRANGE_SD_METRIC  # the official Strict F1 gate
# Label of each official Strict F1 gate, old and current, for anything that publishes its numbers.
GATE_VERSIONS = {OSNR_SD_METRIC: "gate v1", SNRRANGE_SD_METRIC: "gate v2"}
PRIMARY_METRICS = {PRIMARY: PRIMARY_GATES, OSNR_SD_METRIC: OSNR_SD_GATES, SNRRANGE_SD_METRIC: SNRRANGE_SD_GATES}
PRIMARY_ERR_ATTRS = (*ERR_ATTRS, "snr_db")
HIST_MAX = {
    "range_m": 2.0,
    "azimuth_deg": 8.0,
    "elevation_deg": 40.0,
    "doppler_mps": 1.0,
    "rcs_dbsm": 100.0,
    "snr_db": 40.0,
}
HIST_BINS = 2000  # linear |error| bins on [0, max); bin HIST_BINS is the overflow
DENSITY_EDGES_M = (30.0, 60.0, 120.0)
DENSITY_BANDS = ("0-30", "30-60", "60-120", "120+")


def range_band(r: np.ndarray) -> np.ndarray:
    """Index of the :data:`DENSITY_BANDS` band of every range."""
    return np.searchsorted(np.asarray(DENSITY_EDGES_M), np.asarray(r, np.float64), side="right")


def score_scan_primary(pred: dict, gt: dict, ambiguity: float, metric: str = PRIMARY) -> dict[str, float]:
    """Additive counts of one gate for one scan (``ambiguity``: the GT scan's A, as in :func:`score_scan`).

    ``metric`` picks the gate from :data:`PRIMARY_METRICS`: :data:`PRIMARY` (``sn_k3_noel``, default) or
    :data:`OSNR_SD_METRIC` (``sn_osnr_sd``) or :data:`SNRRANGE_SD_METRIC` (``sn_snrrange_sd``), which also need
    ``gt["snr_db"]`` and the scan's ego speed ``gt["ego_mps"]``.

    Keys (``N`` = ``metric``): ``n_gt``, ``n_pred``, ``scans``; points per GT range band ``n_gt_b{b}`` /
    ``n_pred_b{b}``; ``N_tp`` and its split by the GT point's band (``N_tp_gtb{b}``, recall) and the predicted point's
    band (``N_tp_predb{b}``, precision); per error attribute of the matched pairs ``N_err_{attr}_sum`` (absolute),
    ``_ssum`` (signed), ``_n`` and a histogram of the absolute error ``N_h_{attr}_{bin}`` (for pooled medians). Range,
    azimuth and Doppler errors are bounded by their own gates; elevation, RCS and SNR are not gated. SNR errors need
    ``snr_db`` in both clouds.
    """
    gate_spec = PRIMARY_METRICS[metric]
    n_g, n_p = len(gt["range_m"]), len(pred["range_m"])
    c: dict[str, float] = {"n_gt": n_g, "n_pred": n_p, "scans": 1}
    bg, bp = range_band(gt["range_m"]), range_band(pred["range_m"])
    for b in range(len(DENSITY_BANDS)):
        c[f"n_gt_b{b}"] = int((bg == b).sum())
        c[f"n_pred_b{b}"] = int((bp == b).sum())
    gates = gate_spec.per_gt(gt)  # before the empty-scan return, so a gate's missing inputs raise on every scan
    if n_g == 0 or n_p == 0:
        return c
    cand = _candidates(pred, gt, float(gates["range_m"].max()), float(gates["azimuth_deg"].max()))
    gi, pj = sensor_match(pred, gt, ambiguity, gate_spec, cand)
    c[f"{metric}_tp"] = int(gi.size)
    for b in range(len(DENSITY_BANDS)):
        c[f"{metric}_tp_gtb{b}"] = int((bg[gi] == b).sum())
        c[f"{metric}_tp_predb{b}"] = int((bp[pj] == b).sum())
    d = _deltas(pred, gt, gi, pj, ambiguity)
    if "snr_db" in pred and "snr_db" in gt:
        d["snr_db"] = pred["snr_db"][pj] - gt["snr_db"][gi]
    for attr in PRIMARY_ERR_ATTRS:
        if attr not in d:
            continue
        v = d[attr][np.isfinite(d[attr])]
        a = np.abs(v)
        c[f"{metric}_err_{attr}_sum"] = float(a.sum())
        c[f"{metric}_err_{attr}_ssum"] = float(v.sum())
        c[f"{metric}_err_{attr}_n"] = int(v.size)
        idx = np.minimum((a / HIST_MAX[attr] * HIST_BINS).astype(np.int64), HIST_BINS)
        for b, n in zip(*np.unique(idx, return_counts=True)):
            c[f"{metric}_h_{attr}_{int(b)}"] = int(n)
    return c


def hist_quantile(c: dict[str, float], attr: str, q: float, metric: str = PRIMARY) -> float | None:
    """``q``-quantile of ``|error|`` of ``attr`` from summed ``metric`` counts (linear in a bin; overflow -> max)."""
    h = np.zeros(HIST_BINS + 1)
    pre = f"{metric}_h_{attr}_"
    for k, v in c.items():
        if k.startswith(pre):
            h[int(k[len(pre) :])] += v
    n = h.sum()
    if not n:
        return None
    cum = np.cumsum(h)
    b = int(np.searchsorted(cum, q * n, side="left"))
    if b >= HIST_BINS:
        return HIST_MAX[attr]
    below = cum[b - 1] if b else 0.0
    frac = (q * n - below) / h[b] if h[b] else 0.0
    return (b + frac) * HIST_MAX[attr] / HIST_BINS


def summarize_primary(c: dict[str, float], metric: str = PRIMARY) -> dict[str, float | None]:
    """``metric`` (default ``sn_k3_noel``) precision / recall / F1, point density and recall / precision per range band,
    and the matched-pair error MAE / bias / median / p90 per attribute, from summed :func:`score_scan_primary`
    counts."""

    def g(k: str) -> float:
        return c.get(k, 0)

    out: dict[str, float | None] = {
        "n_gt": g("n_gt"),
        "n_pred": g("n_pred"),
        "scans": g("scans"),
        "count_ratio": g("n_pred") / g("n_gt") if g("n_gt") else None,
    }
    p, r, f = _prf(g(f"{metric}_tp"), g(f"{metric}_tp"), g("n_pred"), g("n_gt"))
    out |= {f"{metric}_precision": p, f"{metric}_recall": r, f"{metric}_f1": f}
    for b, band in enumerate(DENSITY_BANDS):
        n_g, n_p = g(f"n_gt_b{b}"), g(f"n_pred_b{b}")
        out[f"count_ratio_{band}"] = n_p / n_g if n_g else None
        out[f"{metric}_recall_{band}"] = g(f"{metric}_tp_gtb{b}") / n_g if n_g else None
        out[f"{metric}_precision_{band}"] = g(f"{metric}_tp_predb{b}") / n_p if n_p else None
    for attr in PRIMARY_ERR_ATTRS:
        n = g(f"{metric}_err_{attr}_n")
        out[f"{metric}_n_{attr}"] = n
        out[f"{metric}_mae_{attr}"] = g(f"{metric}_err_{attr}_sum") / n if n else None
        out[f"{metric}_bias_{attr}"] = g(f"{metric}_err_{attr}_ssum") / n if n else None
        out[f"{metric}_median_{attr}"] = hist_quantile(c, attr, 0.5, metric)
        out[f"{metric}_p90_{attr}"] = hist_quantile(c, attr, 0.9, metric)
    return out

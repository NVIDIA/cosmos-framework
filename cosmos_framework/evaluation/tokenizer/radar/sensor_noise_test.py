# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import math

import numpy as np
import pytest

from cosmos_framework.evaluation.tokenizer.radar import sensor_noise as sn

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _points(range_m, azimuth_deg, *, elevation=None, rcs=None, doppler=None) -> dict[str, np.ndarray]:
    """A metric point cloud at given polar positions (rows / cols of the nearest cell, for the strict matcher)."""
    r = np.asarray(range_m, np.float64)
    az = np.asarray(azimuth_deg, np.float64)
    n = r.size
    return {
        "row": np.floor(r / sn.RANGE_CELL_M).astype(np.int64),
        "col": np.floor((sn.AZIMUTH_MAX_DEG - az) / sn.AZIMUTH_CELL_DEG).astype(np.int64),
        "range_m": r,
        "azimuth_deg": az,
        "elevation_deg": np.zeros(n) if elevation is None else np.asarray(elevation, np.float64),
        "rcs_dbsm": np.zeros(n) if rcs is None else np.asarray(rcs, np.float64),
        "doppler_mps": np.zeros(n) if doppler is None else np.asarray(doppler, np.float64),
    }


def test_wrap_is_the_shortest_difference_modulo_the_ambiguity() -> None:
    np.testing.assert_allclose(sn.wrap(np.array([0.5, 9.9, -10.1, 19.0]), 20.0), [0.5, 9.9, 9.9, -1.0])


def test_points_from_cells_decodes_centres_attributes_and_undefined_phase() -> None:
    p = sn.points_from_cells(np.array([0, 3]), np.array([0, 1023]), np.array([0.5, -0.5]), np.array([0.0, 1.0]),
                             np.array([0.0, 0.0]), np.array([1.0, 0.0]), 20.0)  # fmt: skip
    np.testing.assert_allclose(p["range_m"], [0.125, 0.875])
    np.testing.assert_allclose(p["azimuth_deg"], [60.0 - 60.0 / 1024, -60.0 + 60.0 / 1024])
    np.testing.assert_allclose(p["elevation_deg"], [10.0, -10.0])  # piecewise around 0: (-20, 0, 20)
    np.testing.assert_allclose(p["rcs_dbsm"], [-7.6, 50.0])
    assert p["doppler_mps"][0] == 0.0 and math.isnan(p["doppler_mps"][1])


def test_match_min_cost_maximises_cardinality_before_cost() -> None:
    # gt 0 is cheapest with pred 0, but taking it would leave gt 1 unmatched (its only edge is pred 0).
    i, j, cost = np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([0.1, 0.9, 0.5])
    gi, pj = sn.match_min_cost(2, 2, i, j, cost)
    assert sorted(zip(gi.tolist(), pj.tolist())) == [(0, 1), (1, 0)]


def test_sensor_matching_is_one_to_one_and_wrap_aware() -> None:
    gt = _points([50.0, 80.0], [0.0, 10.0], doppler=[9.95, 0.0])
    # pred 0 / 1: both near gt 0 (only one may match it); pred 0's velocity -9.95 is 0.1 m/s away across the wrap.
    pred = _points([50.05, 50.02, 80.0], [0.0, 0.0, 10.0], doppler=[-9.95, 9.95, np.nan])
    counts = sn.score_scan(pred, gt, 20.0, strict_radius=0)
    assert counts["n_gt"] == 2 and counts["n_pred"] == 3
    assert counts["sn_tp"] == 1  # gt 1's only candidate has an undefined phase: never passes the Doppler gate
    assert counts["sn_pos_tp"] == 2  # position only: one-to-one, both references matched
    assert counts["sn_posdop_tp"] == 1


def test_practical_gates_are_k_sigma_of_the_noise_model() -> None:
    gt = _points([5.0, 130.0], [0.0, 60.0])
    gates = sn.Gates().per_gt(gt)
    np.testing.assert_allclose(gates["range_m"], [2 * 0.05, 2 * (0.08 + 0.12 * 120.0 / 240.0)])
    np.testing.assert_allclose(gates["azimuth_deg"], [2 * 0.5, 2 * 0.5 / math.cos(math.radians(60.0))])
    np.testing.assert_allclose(gates["doppler_mps"], [0.2, 0.2])
    assert "rcs_dbsm" not in gates and "rcs_dbsm" in sn.Gates(rcs=True).per_gt(gt)


def test_strict_matching_within_cells_and_doppler() -> None:
    gt = _points([50.0, 60.0], [0.0, 0.0], doppler=[1.0, 1.0])
    pred = _points([50.0 + 2 * sn.RANGE_CELL_M, 60.0], [0.0, 0.0], doppler=[1.2, 1.5])
    assert sn.strict_match(pred, gt, 20.0, 0)[0] == 0  # exact cell: pred 1 is 0.5 m/s off, pred 0 is 2 cells off
    assert sn.strict_match(pred, gt, 20.0, 2)[0] == 1  # +-2 cells: pred 0 matches gt 0


def test_loose_gates_match_the_hand_computed_ars620_formulas() -> None:
    cloud = np.array([[100.0, 0.0, 0.0, 10.0, -4.0]], np.float32)  # x = 100 m on boresight, RCS 10 dBsm, v = -4 m/s
    spatial, rcs, doppler = sn.loose_gates(cloud)
    expected = 1.0 + 3.0 * math.sqrt(0.15**2 + (100.0 * math.radians(0.1)) ** 2)
    assert spatial[0] == pytest.approx(expected, rel=1e-6)
    assert rcs[0] == pytest.approx(3.0 * (2.8 + 0.06 * 10.0), rel=1e-6)
    assert doppler[0] == pytest.approx(1.0 + 2.0 * min(0.15 + 0.15 * 4.0, 3.5), rel=1e-6)


def test_loose_counts_are_any_feasible_neighbour_and_many_to_one() -> None:
    gt = _points([100.0, 150.0], [0.0, 0.0], doppler=[0.0, 0.0])
    # Two predictions near gt 0 (both precise; gt 0 recalled once), one far away, one with an undefined velocity.
    pred = _points([100.3, 99.8, 200.0, 150.0], [0.0, 0.0, 0.0, 0.0], doppler=[0.5, -0.5, 0.0, np.nan])
    recalled, precise = sn.loose_counts(pred, gt)
    assert (recalled, precise) == (1, 2)
    counts = sn.score_scan(pred, gt, 20.0)
    assert (counts["rb_gt_hit"], counts["rb_pred_hit"]) == (1, 2)
    # The loose Doppler test is plain (not wrap-aware): 19.9 vs -0.05 is far apart there.
    far = _points([100.0], [0.0], doppler=[19.9])
    assert sn.loose_counts(far, _points([100.0], [0.0], doppler=[-0.05])) == (0, 0)


def test_empty_sides_count_points_but_match_nothing() -> None:
    gt = _points([50.0], [0.0])
    counts = sn.score_scan(_points([], []), gt, 20.0)
    assert counts == {"n_gt": 1, "n_pred": 0, "scans": 1}
    summary = sn.summarize(counts)
    assert summary["sn_f1"] is None and summary["count_ratio"] == 0.0


def test_summarize_pools_counts_into_precision_recall_f1() -> None:
    total = sn.sum_counts(
        [{"n_gt": 10, "n_pred": 5, "sn_tp": 4, "strict_tp": 2}, {"n_gt": 10, "n_pred": 15, "sn_tp": 6}]
    )
    out = sn.summarize(total)
    assert out["sn_precision"] == pytest.approx(10 / 20) and out["sn_recall"] == pytest.approx(10 / 20)
    assert out["sn_f1"] == pytest.approx(0.5)
    assert out["strict_f1"] == pytest.approx(2 * (2 / 20) * (2 / 20) / (4 / 20))
    assert out["count_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("radius", [0, 2])
def test_strict_elevation_error_is_over_the_joint_matches_at_every_radius(radius: int) -> None:
    """Regression: at radius 0 the elevation error used to include cell matches that fail the Doppler gate."""
    gt = _points([50.0, 60.0], [0.0, 0.0], elevation=[0.0, 0.0], doppler=[1.0, 1.0])
    pred = _points([50.0, 60.0], [0.0, 0.0], elevation=[2.0, 4.0], doppler=[1.1, 3.0])  # pred 1 fails the 0.3 m/s gate
    tp, gi, pj = sn.strict_match(pred, gt, 20.0, radius)
    assert tp == 1 and gi.tolist() == [0] and pj.tolist() == [0]
    counts = sn.score_scan(pred, gt, 20.0, strict_radius=radius)
    assert counts["strict_el_err_n"] == counts["strict_tp"] == 1
    assert counts["strict_el_err_sum"] == pytest.approx(2.0)


def test_primary_matching_ignores_elevation_but_gates_range_azimuth_and_doppler() -> None:
    gt = _points([50.0], [0.0], doppler=[0.0])  # 3 sigma at 50 m: range 0.3 m, azimuth 1.5 deg, Doppler 0.3 m/s

    def tp(**kw) -> int:
        pred = _points(kw.get("r", [50.0]), kw.get("az", [0.0]), elevation=kw.get("el"), doppler=kw.get("v", [0.0]))
        return sn.score_scan_primary(pred, gt, 20.0).get(f"{sn.PRIMARY}_tp", 0)

    assert tp(el=[10.0]) == 1  # 10 sigma off in elevation: still a match
    gated = sn.score_scan(_points([50.0], [0.0], elevation=[10.0]), gt, 20.0)
    assert gated["sn_k3_tp"] == 0  # the elevation-gated metric drops it
    assert (tp(r=[50.25]), tp(r=[50.35])) == (1, 0)
    assert (tp(az=[1.4]), tp(az=[1.6])) == (1, 0)
    assert (tp(v=[0.25]), tp(v=[0.35]), tp(v=[np.nan])) == (1, 0, 0)


def test_primary_doppler_gate_is_wrap_aware() -> None:
    gt = _points([50.0], [0.0], doppler=[9.9])
    across_wrap = sn.score_scan_primary(_points([50.0], [0.0], doppler=[-9.95]), gt, 20.0)  # 0.15 m/s apart
    assert across_wrap[f"{sn.PRIMARY}_tp"] == 1
    too_far = sn.score_scan_primary(_points([50.0], [0.0], doppler=[-9.5]), gt, 20.0)  # 0.6 m/s apart
    assert too_far[f"{sn.PRIMARY}_tp"] == 0


def test_primary_reports_ungated_matched_errors_and_density_per_range_band() -> None:
    gt = _points([10.0, 40.0, 100.0, 200.0], [0.0] * 4, elevation=[0.0] * 4, rcs=[0.0] * 4)
    gt["snr_db"] = np.zeros(4)
    # gt 0 / 1 matched with elevation / RCS / SNR errors; gt 2 unmatched (0.6 m off); gt 3 has no prediction.
    pred = _points([10.0, 40.0, 100.6, 15.0, 45.0], [0.0] * 5, elevation=[4.0, -8.0, 0, 0, 0], rcs=[3.0, 1.0, 0, 0, 0])
    pred["snr_db"] = np.array([2.0, 2.0, 0.0, 0.0, 0.0])
    total = sn.sum_counts([sn.score_scan_primary(pred, gt, 20.0)])
    out = sn.summarize_primary(total)
    assert out[f"{sn.PRIMARY}_f1"] == pytest.approx(2 * 2 / 9)
    assert out[f"{sn.PRIMARY}_mae_elevation_deg"] == pytest.approx(6.0)
    assert out[f"{sn.PRIMARY}_bias_elevation_deg"] == pytest.approx(-2.0)
    assert out[f"{sn.PRIMARY}_median_elevation_deg"] == pytest.approx(4.0, abs=0.03)  # from the 0.02 deg histogram bins
    assert out[f"{sn.PRIMARY}_mae_rcs_dbsm"] == pytest.approx(2.0)
    assert out[f"{sn.PRIMARY}_mae_snr_db"] == pytest.approx(2.0)
    assert out["count_ratio"] == pytest.approx(5 / 4)
    assert [out[f"count_ratio_{b}"] for b in sn.DENSITY_BANDS] == [2.0, 2.0, 1.0, 0.0]
    assert out[f"{sn.PRIMARY}_recall_0-30"] == 1.0 and out[f"{sn.PRIMARY}_recall_60-120"] == 0.0


def _osnr_gt(
    range_m: list[float],
    azimuth_deg: list[float],
    snr_db: list[float],
    ego_mps: float,
    doppler: list[float] | None = None,
) -> dict:
    gt = _points(range_m, azimuth_deg, doppler=doppler)
    gt["snr_db"] = np.asarray(snr_db, np.float64)
    gt["ego_mps"] = float(ego_mps)
    return gt


def test_osnr_sd_halfwidths_follow_the_published_formulas() -> None:
    gt = _osnr_gt([0.5, 10.0, 50.0, 150.0, 30.0], [0.0, 0.0, 45.0, 60.0, -10.0], [12.0, 15.0, 20.0, 25.0, 30.0], 15.0)
    half = sn.OSNR_SD_GATES.per_gt(gt)
    assert set(half) == {"range_m", "azimuth_deg", "doppler_mps"}  # no elevation gate
    snr, r, az = gt["snr_db"], gt["range_m"], np.deg2rad(gt["azimuth_deg"])
    np.testing.assert_allclose(half["range_m"], 4 * np.hypot(0.125, 0.62 * 10 ** (-(snr - 12.5) / 20)))
    np.testing.assert_allclose(half["range_m"], [2.7, 1.9, 1.16, 0.77, 0.60], atol=0.03)  # the bake-off's rounded table
    np.testing.assert_allclose(half["azimuth_deg"], 3 * np.maximum(0.5 / np.cos(az), np.rad2deg(0.2 / r)))
    s0, s_az, s_v, e = 0.0544, 0.00829, 0.00262, 0.114  # the fit, as published to 3 significant digits
    v = 15.0
    sigma_d = np.sqrt(s0**2 + (v * np.sin(az) * s_az) ** 2 + (v * np.cos(az) * s_v) ** 2)
    sigma_d = np.hypot(sigma_d, v * np.abs(np.sin(az)) * e / np.maximum(r, 1.0))
    np.testing.assert_allclose(half["doppler_mps"], 4 * sigma_d, rtol=2e-3)
    assert half["doppler_mps"][2] == pytest.approx(0.44, abs=0.01)  # 45 deg, 50 m, 15 m/s
    stopped = sn.OSNR_SD_GATES.per_gt({**gt, "ego_mps": 0.0})["doppler_mps"]
    np.testing.assert_allclose(stopped, 4 * sn.OSNR_SD["sd_params"][0])  # ~0.22 m/s everywhere when stopped
    assert sn.q68_range_snr(np.array([0.0]))[0] == sn.q68_range_snr(np.array([10.0]))[0]  # SNR clamped at 10 dB


@pytest.mark.parametrize("metric", ["sn_osnr_sd", "sn_snrrange_sd"])
@pytest.mark.parametrize("missing", ["snr_db", "ego_mps"])
@pytest.mark.parametrize("n_gt,n_pred", [(1, 1), (1, 0), (0, 1)])
def test_osnr_sd_refuses_to_score_without_snr_or_ego_speed(metric: str, missing: str, n_gt: int, n_pred: int) -> None:
    gt = _osnr_gt([50.0] * n_gt, [0.0] * n_gt, [20.0] * n_gt, 10.0)
    del gt[missing]
    with pytest.raises(KeyError, match=f"{metric} needs"):  # also on empty scans, whatever the model generated
        sn.score_scan_primary(_points([50.0] * n_pred, [0.0] * n_pred), gt, 20.0, metric=metric)


def test_snrrange_sd_halfwidths_follow_the_published_formulas() -> None:
    r, az, snr = (
        [0.5, 5.0, 10.0, 50.0, 150.0, 30.0],
        [0.0, 0.0, 0.0, 45.0, 60.0, -10.0],
        [8.0, 30.0, 12.0, 20.0, 25.0, 45.0],
    )
    gt = _osnr_gt(r, az, snr, 15.0)
    half, base = sn.SNRRANGE_SD_GATES.per_gt(gt), sn.OSNR_SD_GATES.per_gt(gt)
    assert set(half) == {"range_m", "azimuth_deg", "doppler_mps"}
    s, rr, a = np.asarray(snr), np.maximum(np.asarray(r), 1.0), np.deg2rad(np.asarray(az))
    u = 10 ** (-(np.clip(s, 10, 40) - 12.5) / 20)
    q68 = np.hypot(0.125, 0.62 * 10 ** (-(np.maximum(s, 10) - 12.5) / 20))
    rng = 3.48959 * np.sqrt(q68 * np.hypot(0.12396, 0.98856 * u**1.40872))
    np.testing.assert_allclose(half["range_m"], rng, rtol=1e-4)
    azl = 2.57879 * 0.70940 * u ** (0.53222 / 2) / np.cos(a) * np.hypot((rr / 50) ** -0.25716, 11.16045 / rr)
    np.testing.assert_allclose(half["azimuth_deg"], np.maximum(azl, 3 * np.rad2deg(0.2 / np.asarray(r))), rtol=1e-4)
    np.testing.assert_array_equal(half["doppler_mps"], base["doppler_mps"])  # Doppler is sn_osnr_sd's
    # the 0.2 m cross-range floor of sn_osnr_sd holds in the near field (0.5 m, 5 m); further out the fitted law sets the width
    assert half["azimuth_deg"][0] == pytest.approx(base["azimuth_deg"][0]) and half["azimuth_deg"][1] == pytest.approx(
        base["azimuth_deg"][1]
    )
    assert half["azimuth_deg"][3] < base["azimuth_deg"][3]  # strong return at 50 m: narrower than sn_osnr_sd
    assert half["range_m"][2] > base["range_m"][2]  # weak return (12 dB): wider than sn_osnr_sd


def test_snrrange_sd_matches_the_offline_fit_and_handles_the_clamped_edges() -> None:
    # SNR below / above the 10-40 dB clip, r -> 0 (range law at 1 m, 0.2 m cross-range floor at 0.1 m), |az| beyond the 89 deg cap;
    # golden values from the offline implementation the constants were fitted with
    gt = _osnr_gt([0.3, 4.0, 50.0, 120.0, 250.0], [0.0, 30.0, -45.0, 89.5, 10.0], [5.0, 12.0, 20.0, 33.0, 60.0], 10.0)
    half = sn.SNRRANGE_SD_GATES.per_gt(gt)
    golden_range = [3.892488354090717, 2.964061036302292, 1.0594396709348248, 0.46557224901454414, 0.43535087912756815]
    golden_az = [114.59155902616465, 8.59436692696235, 2.106634400791868, 44.96151040652543, 0.5300238695590775]
    np.testing.assert_allclose(half["range_m"], golden_range, rtol=1e-12)
    np.testing.assert_allclose(half["azimuth_deg"], golden_az, rtol=1e-12)
    empty = sn.score_scan_primary(_points([], []), _osnr_gt([], [], [], 10.0), 20.0, metric=sn.SNRRANGE_SD_METRIC)
    assert empty["n_gt"] == 0 and f"{sn.SNRRANGE_SD_METRIC}_tp" not in empty


def test_snrrange_sd_tracks_snr_where_sn_osnr_sd_is_flat_and_keeps_its_own_keys() -> None:
    def tp(pred: dict, gt: dict, metric: str) -> int:
        return sn.score_scan_primary(pred, gt, 20.0, metric=metric).get(f"{metric}_tp", 0)

    # 1.2 deg azimuth offset at 50 m boresight: sn_osnr_sd allows 1.5 deg at every SNR; sn_snrrange_sd allows ~1.9 deg at 12 dB
    # (weak returns scatter more) and ~0.94 deg at 35 dB
    off = _points([50.0], [1.2])
    weak, strong = _osnr_gt([50.0], [0.0], [12.0], 10.0), _osnr_gt([50.0], [0.0], [35.0], 10.0)
    assert [tp(off, g, sn.OSNR_SD_METRIC) for g in (weak, strong)] == [1, 1]
    assert [tp(off, g, sn.SNRRANGE_SD_METRIC) for g in (weak, strong)] == [1, 0]
    counts = sn.score_scan_primary(off, weak, 20.0, metric=sn.SNRRANGE_SD_METRIC)
    assert f"{sn.SNRRANGE_SD_METRIC}_tp" in counts and f"{sn.OSNR_SD_METRIC}_tp" not in counts
    assert sn.summarize_primary(counts, metric=sn.SNRRANGE_SD_METRIC)[f"{sn.SNRRANGE_SD_METRIC}_f1"] == 1.0
    assert sn.PRIMARY_METRICS[sn.OSNR_SD_METRIC] is sn.OSNR_SD_GATES  # the 2026-11-02 gate stays selectable by name


def test_osnr_sd_range_gate_tracks_snr_and_azimuth_floor_helps_the_near_field() -> None:
    def tp(pred: dict, gt: dict, metric: str) -> int:
        return sn.score_scan_primary(pred, gt, 20.0, metric=metric).get(f"{metric}_tp", 0)

    # 1.0 m range offset at 50 m: inside the half-width at SNR 20 dB (1.16 m), outside at 30 dB (0.60 m) and outside the
    # default sn_k3_noel gate (3 x 0.11 m at 50 m).
    off = _points([51.0], [0.0])
    assert tp(off, _osnr_gt([50.0], [0.0], [20.0], 10.0), sn.OSNR_SD_METRIC) == 1
    assert tp(off, _osnr_gt([50.0], [0.0], [30.0], 10.0), sn.OSNR_SD_METRIC) == 0
    assert tp(off, _points([50.0], [0.0]), sn.PRIMARY) == 0
    # 4 deg azimuth offset at 5 m (0.35 m sideways): the 0.2 m floor gives 3 x 2.29 deg; sn_k3_noel allows 1.5 deg.
    near = _points([5.0], [4.0])
    assert tp(near, _osnr_gt([5.0], [0.0], [30.0], 10.0), sn.OSNR_SD_METRIC) == 1
    assert tp(near, _points([5.0], [0.0]), sn.PRIMARY) == 0


def test_osnr_sd_doppler_gate_widens_with_ego_speed_and_stays_wrap_aware() -> None:
    def tp(pred_v: float, gt_v: float, ego: float) -> int:
        gt = _osnr_gt([50.0], [45.0], [30.0], ego, doppler=[gt_v])
        pred = _points([50.0], [45.0], doppler=[pred_v])
        return sn.score_scan_primary(pred, gt, 20.0, metric=sn.OSNR_SD_METRIC).get(f"{sn.OSNR_SD_METRIC}_tp", 0)

    assert (tp(0.3, 0.0, 15.0), tp(0.3, 0.0, 0.0)) == (1, 0)  # half-width 0.44 m/s moving, 0.22 m/s stopped
    assert tp(-9.8, 9.9, 15.0) == 1  # 0.3 m/s apart across the +-10 m/s wrap
    assert tp(np.nan, 0.0, 15.0) == 0  # undefined Doppler phase never matches


def test_osnr_sd_vector_sigma_d_reduces_to_the_scalar_form_for_boresight_motion() -> None:
    r, az = np.array([0.5, 10.0, 50.0, 150.0]), np.array([0.0, 30.0, -45.0, 60.0])
    np.testing.assert_allclose(sn.sigma_doppler_fit_vec(r, az, 15.0, 0.0), sn.sigma_doppler_fit(r, az, 15.0))
    gt = _osnr_gt(list(r), list(az), [20.0] * 4, 15.0)
    plain = sn.OSNR_SD_GATES.per_gt(gt)["doppler_mps"]
    np.testing.assert_allclose(sn.OSNR_SD_GATES.per_gt({**gt, "ego_vxy": np.array([15.0, 0.0])})["doppler_mps"], plain)
    # a 3-vector (vx, vy, vz) is read as its planar part
    np.testing.assert_allclose(
        sn.OSNR_SD_GATES.per_gt({**gt, "ego_vxy": np.array([15.0, 0.0, 0.3])})["doppler_mps"], plain
    )


def test_osnr_sd_halfwidths_reject_a_non_finite_ego_speed_or_sensor_velocity() -> None:
    gt = _osnr_gt([10.0], [0.0], [20.0], 15.0)
    with pytest.raises(ValueError, match=r"ego_mps'\] must be finite"):
        sn.halfwidths_osnr_sd({**gt, "ego_mps": np.float64("nan")})
    with pytest.raises(ValueError, match=r"ego_vxy'\] must be finite"):
        sn.halfwidths_osnr_sd({**gt, "ego_vxy": np.array([np.inf, 0.0])})


def test_osnr_sd_doppler_gate_follows_the_sensors_own_sideways_motion() -> None:
    """A front radar in a turn: its mount slides sideways at vy = 1.5 m/s (yaw rate x lever arm) while driving 12 m/s.
    A near point straight ahead then sweeps across the beam (tangential speed 1.5 m/s), so its Doppler scatters more
    than the boresight-only model allows."""
    vx, vy, r = 12.0, 1.5, 1.4
    s0, s_az, s_v, e = sn.OSNR_SD["sd_params"]
    by_hand = np.sqrt(s0**2 + (vy * s_az) ** 2 + (vx * s_v) ** 2 + (vy * e / r) ** 2)  # az = 0: v_r = vx, v_t = vy
    assert sn.sigma_doppler_fit_vec(np.array([r]), np.array([0.0]), vx, vy)[0] == pytest.approx(by_hand)

    def tp(vxy: np.ndarray | None) -> int:
        gt = _osnr_gt([r], [0.0], [30.0], float(np.hypot(vx, vy)), doppler=[-vx])
        if vxy is not None:
            gt["ego_vxy"] = vxy
        pred = _points([r], [0.0], doppler=[-vx + 0.4])
        return sn.score_scan_primary(pred, gt, 20.0, metric=sn.OSNR_SD_METRIC).get(f"{sn.OSNR_SD_METRIC}_tp", 0)

    # boresight-only reading: half-width 4 x 0.063 = 0.25 m/s, the 0.4 m/s offset misses; sensor velocity: 0.55 m/s
    assert (tp(None), tp(np.array([vx, vy]))) == (0, 1)


def test_osnr_sd_summary_uses_its_own_key_prefix_and_leaves_the_default_untouched() -> None:
    gt = _osnr_gt([10.0, 40.0, 100.0], [0.0] * 3, [20.0] * 3, 10.0)
    pred = _points([10.5, 40.0, 103.0], [0.0] * 3)
    counts = sn.sum_counts([sn.score_scan_primary(pred, gt, 20.0, metric=sn.OSNR_SD_METRIC)])
    assert not any(k.startswith(sn.PRIMARY) for k in counts)
    out = sn.summarize_primary(counts, metric=sn.OSNR_SD_METRIC)
    assert out[f"{sn.OSNR_SD_METRIC}_f1"] == pytest.approx(2 / 3)
    assert out[f"{sn.OSNR_SD_METRIC}_mae_range_m"] == pytest.approx(0.25)
    assert sn.summarize_primary(counts)[f"{sn.PRIMARY}_f1"] == 0.0  # the default reads only sn_k3_noel counts
    # the extra GT keys do not change the default gate's result
    assert sn.score_scan_primary(pred, gt, 20.0) == sn.score_scan_primary(
        pred, _points([10.0, 40.0, 100.0], [0.0] * 3), 20.0
    )


def test_osnr_sd_range_errors_beyond_the_histogram_are_capped_in_quantiles_but_exact_in_the_mae() -> None:
    gt = _osnr_gt([50.0, 80.0], [0.0, 0.0], [10.0, 10.0], 10.0)  # SNR 10 dB: range half-width ~3.3 m
    pred = _points([52.5, 82.75], [0.0, 0.0])
    out = sn.summarize_primary(sn.score_scan_primary(pred, gt, 20.0, metric=sn.OSNR_SD_METRIC), sn.OSNR_SD_METRIC)
    assert out[f"{sn.OSNR_SD_METRIC}_f1"] == 1.0
    assert out[f"{sn.OSNR_SD_METRIC}_mae_range_m"] == pytest.approx(2.625)
    assert out[f"{sn.OSNR_SD_METRIC}_median_range_m"] == sn.HIST_MAX["range_m"]  # 2 m histogram cap

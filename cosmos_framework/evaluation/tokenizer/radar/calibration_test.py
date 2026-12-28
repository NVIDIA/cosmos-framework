# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from cosmos_framework.evaluation.tokenizer.radar import calibration as cal
from cosmos_framework.evaluation.tokenizer.radar import sensor_noise as sn

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CUTOFFS = [0.1, 0.2, 0.3, 0.4]
N_REAL = [100, 100, 100, 100]
N_PRED = [180, 130, 90, 60]  # ratio 1.8, 1.3, 0.9, 0.6


def test_density_cutoff_interpolates_inside_the_crossing_interval() -> None:
    c = cal.density_cutoff(CUTOFFS, N_PRED, N_REAL)
    assert c.edge is None
    assert c.value == pytest.approx(0.2 + (1.3 - 1.0) / (1.3 - 0.9) * 0.1)


def test_density_cutoff_is_clamped_and_flagged_at_the_grid_edges() -> None:
    assert cal.density_cutoff(CUTOFFS, N_PRED, N_REAL, target=2.0) == cal.Cutoff(0.1, "below_target_at_lowest_cutoff")
    assert cal.density_cutoff(CUTOFFS, N_PRED, N_REAL, target=0.5) == cal.Cutoff(0.4, "above_target_at_highest_cutoff")
    with pytest.raises(ValueError, match="strictly increasing"):
        cal.density_cutoff([0.3, 0.2, 0.1, 0.4], N_PRED, N_REAL)


def test_operating_points_lean_to_lower_cutoffs_for_more_points() -> None:
    pts = cal.operating_points(CUTOFFS, N_PRED, N_REAL)
    assert list(pts) == [1.0, 1.1, 1.2]
    assert pts[1.0].value > pts[1.1].value > pts[1.2].value
    assert pts[1.2].value == pytest.approx(0.2 + (1.3 - 1.2) / (1.3 - 0.9) * 0.1)


def test_average_precision_on_a_hand_computed_curve() -> None:
    precision = np.array([0.5, 0.8, 0.6])  # cut-offs ascending: recall falls, precision dips at the top
    recall = np.array([0.9, 0.5, 0.2])
    # high -> low: recall 0.2 (p 0.6 -> running max 0.8), 0.5 (0.8), 0.9 (0.5)
    assert cal.average_precision(precision, recall) == pytest.approx(0.2 * 0.8 + 0.3 * 0.8 + 0.4 * 0.5)
    batch = cal.average_precision(np.stack([precision, precision]), np.stack([recall, recall]))
    np.testing.assert_allclose(batch, [0.6, 0.6])


def test_average_precision_follows_recall_when_it_is_not_monotonic_in_the_cutoff() -> None:
    """A moving-point subset: recall 0 at the lowest cut-off and 1 at a higher one (its matches moved between subsets)."""
    precision = np.array([0.5, 1.0, 1.0])
    recall = np.array([0.0, 1.0, 0.5])
    # in recall order: (0, 0.5), (0.5, 1.0), (1.0, 1.0); the envelope is 1.0 everywhere, so AP = 1.0 (cut-off order: 0.5)
    assert cal.average_precision(precision, recall) == pytest.approx(1.0)


def test_f1_optimal_takes_the_lowest_cutoff_on_a_tie() -> None:
    idx, cutoff, best = cal.f1_optimal(CUTOFFS, np.array([0.2, 0.5, 0.5, 0.1]))
    assert (int(idx), float(cutoff), float(best)) == (1, 0.2, 0.5)


def _cloud(range_m, azimuth_deg, doppler_mps) -> dict[str, np.ndarray]:
    n = len(range_m)
    return {
        "range_m": np.asarray(range_m, np.float64),
        "azimuth_deg": np.asarray(azimuth_deg, np.float64),
        "elevation_deg": np.zeros(n),
        "doppler_mps": np.asarray(doppler_mps, np.float64),
        "rcs_dbsm": np.zeros(n),
        "snr_db": np.full(n, 30.0),
    }


def test_compensate_moves_a_static_point_and_rewraps_its_doppler() -> None:
    p = _cloud([20.0], [0.0], [sn.wrap(-15.0, 20.0)])  # static point ahead at 15 m/s ego speed, A = 20 m/s
    out = cal.compensate(p, 1.0, 15.0, 16.0, 20.0, 25.0)
    assert out["range_m"][0] == pytest.approx(19.0)
    assert out["doppler_mps"][0] == pytest.approx(sn.wrap(-16.0, 25.0))
    behind = cal.compensate(_cloud([0.5], [0.0], [0.0]), 1.0, 10.0, 10.0, 20.0, 20.0)
    assert len(behind["range_m"]) == 0  # the sensor drove past it


def test_compensate_static_keeps_moving_points_as_measured() -> None:
    p = _cloud([20.0, 30.0], [0.0, 10.0], [sn.wrap(-10.0, 20.0), 3.0])
    static = cal.static_mask(p, 10.0, 20.0)
    assert static.tolist() == [True, False]
    out = cal.compensate_static(p, 0.5, 10.0, 10.0, 20.0, 20.0, static)
    assert out["range_m"].tolist() == pytest.approx([19.5, 30.0])
    assert out["doppler_mps"][1] == 3.0


def test_ceiling_counts_match_a_static_world_after_compensation() -> None:
    """A static world seen from a car at 20 m/s: the compensated previous scan matches every current point, and it
    would not without the compensation (the points moved 1 m, outside the range gate)."""
    period, v, a = 0.05, 20.0, 20.0
    world_x = np.array([15.0, 25.0, 40.0, 60.0])
    world_y = np.array([0.0, 2.0, -3.0, 5.0])
    scans = []
    for t in range(3):
        x = world_x - v * period * t
        r, az = np.hypot(x, world_y), np.rad2deg(np.arctan2(world_y, x))
        scans.append(_cloud(r, az, sn.wrap(-v * np.cos(np.deg2rad(az)), a)))
    ego, amb = [v, v, v], [a, a, a]
    got = cal.ceiling_counts_v1(scans, ego, amb, period, [1, 2])
    assert got == {"ceiling_tp": 8, "ceiling_npred": 8, "ceiling_ngt": 8}
    raw_tp, _, _ = cal.match_counts(scans[0], {**scans[1], "ego_mps": v}, a)
    assert raw_tp == 0
    with pytest.raises(ValueError, match="needs scan t - 1"):
        cal.ceiling_counts_v1(scans, ego, amb, period, [0])


def test_official_metric_name_is_the_sensor_noise_one() -> None:
    assert cal.OFFICIAL_METRIC == sn.OFFICIAL_METRIC == sn.SNRRANGE_SD_METRIC == "sn_snrrange_sd"
    assert sn.GATE_VERSIONS[cal.OFFICIAL_METRIC] == "gate v2" and sn.GATE_VERSIONS[sn.OSNR_SD_METRIC] == "gate v1"


def test_travel_and_scan_period() -> None:
    assert cal.scan_period_s([0, 3, 6, 9]) == pytest.approx(0.1)
    assert cal.travel_m([10.0, 12.0, 14.0], 0, 2, 0.1) == pytest.approx(1.1 + 1.3)


# ------------------------------------------------------------------------------------------------------- ceiling_v2
def _world_map(seed: int = 0) -> np.ndarray:
    """Static map features in a world frame: curb-like lines and scattered posts, 5-150 m ahead."""
    rng = np.random.default_rng(seed)
    s = np.linspace(5, 150, 3000)
    lines = [np.c_[s, np.full_like(s, y) + 0.002 * s**1.5 * k] for y, k in ((-6, 0), (6, 0), (-12, 1), (14, -1))]
    return np.concatenate([*lines, np.c_[rng.uniform(5, 150, 2500), rng.uniform(-60, 60, 2500)]])


def _to_cells(q: np.ndarray) -> np.ndarray:
    row = np.floor(np.hypot(q[:, 0], q[:, 1]) / sn.RANGE_CELL_M).astype(np.int64)
    col = np.floor((sn.AZIMUTH_MAX_DEG - np.rad2deg(np.arctan2(q[:, 1], q[:, 0]))) / sn.AZIMUTH_CELL_DEG).astype(
        np.int64
    )
    ok = (q[:, 0] > 0) & (row < sn.RANGE_BINS) & (col >= 0) & (col < sn.AZIMUTH_COLS)
    return np.unique(np.c_[row[ok], col[ok]], axis=0)


def _render(world, poses, a=20.0, mover_share=0.0, seed=1):
    """Sparse map control rows for poses [(heading, position, sensor velocity), ...]: the predicted static-world Doppler
    phase per map cell in view; a share of the cells gets a random (mover) Doppler."""
    rng = np.random.default_rng(seed)
    index, values = [], []
    for t, (psi, pos, vel) in enumerate(poses):
        cells = _to_cells(cal.to_later_frame(world, psi, pos))
        az = cal.cell_azimuth_rad(cells[:, 1])
        v = -(vel[0] * np.cos(az) + vel[1] * np.sin(az))
        movers = rng.random(len(v)) < mover_share
        v[movers] = rng.uniform(-a / 2, a / 2, movers.sum())
        phase = np.pi * sn.wrap(v, a) / (a / 2)
        index.append(np.c_[np.full(len(cells), t), cells])
        values.append(np.c_[np.zeros((len(cells), 3)), np.sin(phase), np.cos(phase)])
    return np.concatenate(index), np.concatenate(values)


def test_scan_intervals_prefer_sensor_time_then_radar_cycles_then_50_ms() -> None:
    dt, src = cal.scan_intervals_s(5, [0, 50_100, None, 150_000, 140_000], [10, 11, 13, 14, 15])
    assert dt == pytest.approx([0.0501, 0.1, 0.05, 0.05])
    assert src == ["sensor_time", "scan_index", "scan_index", "scan_index"]
    dt, src = cal.scan_intervals_s(3, None, [4, 4, None])
    assert dt == pytest.approx([0.05, 0.05]) and src == ["nominal", "nominal"]  # a repeated or unknown cycle: 50 ms


def test_velocity_fit_recovers_lateral_speed_through_the_wrap_and_movers() -> None:
    vel = np.array([23.0, -0.65])
    index, values = _render(_world_map(), [(0.0, np.zeros(2), vel)], a=18.6, mover_share=0.3)
    fit = cal.fit_sensor_velocity(cal.cell_azimuth_rad(index[:, 2]), values[:, 3], values[:, 4], 18.6, 23.0)
    assert fit == pytest.approx(vel, abs=0.02)
    assert cal.fit_sensor_velocity(np.zeros(5), np.zeros(5), np.ones(5), 20.0, 10.0) is None  # too few map cells


def test_heading_registration_recovers_a_curve() -> None:
    vel, dpsi = np.array([8.4, -0.65]), np.deg2rad(-0.55)
    d = cal.step_displacement(vel, vel, dpsi, cal.RADAR_PERIOD_S)
    index, _ = _render(_world_map(), [(0.0, np.zeros(2), vel), (dpsi, d, vel)])
    psi, gain, informative = cal.register_heading(
        index[index[:, 0] == 0, 1:], index[index[:, 0] == 1, 1:], vel, vel, cal.RADAR_PERIOD_S
    )
    assert informative and gain > 0.05
    assert np.rad2deg(psi) == pytest.approx(-0.55, abs=0.03)


def test_clip_motion_chains_poses_and_falls_back_without_a_map() -> None:
    v, w = np.array([10.0, 0.0]), np.deg2rad(0.5)  # 0.5 deg heading change per scan
    psis, pos = [k * w for k in range(4)], [np.zeros(2)]
    for k in range(1, 4):
        pos.append(pos[-1] + cal.rotation(psis[k - 1]) @ cal.step_displacement(v, v, w, cal.RADAR_PERIOD_S))
    index, values = _render(_world_map(), [(psis[k], pos[k], v) for k in range(4)])
    dt, src = cal.scan_intervals_s(4, None, [7, 8, 9, 10])
    m = cal.clip_motion(index, values, np.full(4, 20.0), np.full(4, 10.0), 0, 3, dt, src)
    assert not m.velocity_fallback and not m.heading_flat and set(m.interval_source.values()) == {"scan_index"}
    dpsi, d = m.relative(1, 3)
    assert np.rad2deg(dpsi) == pytest.approx(1.0, abs=0.05)
    assert d == pytest.approx(cal.rotation(psis[1]).T @ (pos[3] - pos[1]), abs=0.02)
    empty = cal.clip_motion(np.zeros((0, 3)), np.zeros((0, 5)), np.full(3, 20.0), np.full(3, 7.0), 0, 2, [0.05, 0.05])
    assert empty.velocity_fallback == [0, 1, 2] and empty.heading_flat == [1, 2]
    assert empty.relative(0, 2)[1] == pytest.approx([0.7, 0.0])  # straight line at the ego speed, as ceiling_v1


def _scan(world: np.ndarray, psi: float, pos: np.ndarray, vel: np.ndarray, a: float) -> dict[str, np.ndarray]:
    q = cal.to_later_frame(world, psi, pos)
    q = q[q[:, 0] > 1.0]
    az = np.rad2deg(np.arctan2(q[:, 1], q[:, 0]))
    return _cloud(np.hypot(q[:, 0], q[:, 1]), az, sn.wrap(cal.static_value(az, 0.0, vel), a))


def test_ceiling_v2_follows_a_turn_that_ceiling_v1_misses() -> None:
    """A static world seen from a car turning at 25 deg/s with a lateral sensor speed: v2 (yaw, lateral motion) puts
    the previous scan exactly on the current one and matches every point; v1 (straight line) leaves it rotated by the
    heading change and loses points."""
    rng = np.random.default_rng(3)
    world = np.c_[rng.uniform(20, 150, 300), rng.uniform(-40, 40, 300)]
    vel, w, amb = np.array([12.0, 1.5]), np.deg2rad(25.0) * cal.RADAR_PERIOD_S, [24.7, 20.5, 18.6]
    psis, pos = [0.0, w, 2 * w], [np.zeros(2)]
    for k in (1, 2):
        pos.append(pos[-1] + cal.rotation(psis[k - 1]) @ cal.step_displacement(vel, vel, w, cal.RADAR_PERIOD_S))
    keep = np.all([cal.to_later_frame(world, psis[k], pos[k])[:, 0] > 1.0 for k in range(3)], axis=0)
    real = [_scan(world[keep], psis[k], pos[k], vel, amb[k]) for k in range(3)]
    motion = cal.ClipMotion(0, {k: vel for k in range(3)}, dict(enumerate(psis)), dict(enumerate(pos)), [], [], {})
    pred = cal.ceiling_cloud_v2(real[0], motion, 0, 1, amb[0], amb[1])
    inside = np.abs(real[1]["azimuth_deg"]) < sn.AZIMUTH_MAX_DEG
    assert pred["azimuth_deg"] == pytest.approx(real[1]["azimuth_deg"][inside], abs=1e-9)
    assert pred["doppler_mps"] == pytest.approx(real[1]["doppler_mps"][inside], abs=1e-9)
    ego = [float(np.hypot(*vel))] * 3
    v2 = cal.ceiling_counts_v2(real, ego, amb, motion, [1, 2])
    assert v2["ceiling_tp"] == v2["ceiling_npred"]
    v1 = cal.ceiling_counts_v1(real, ego, amb, cal.RADAR_PERIOD_S, [1, 2])
    assert v1["ceiling_tp"] < 0.95 * v2["ceiling_tp"]  # 542 of 597 here
    with pytest.raises(ValueError, match="needs scan"):
        cal.ceiling_counts_v2(real, ego, amb, motion, [3])


def test_ceiling_v2_rewraps_a_movers_doppler_into_the_current_ambiguity() -> None:
    """A car ahead closing at 14 m/s (radial -14) while the ego drives 20 m/s. Its wrapped reading is 10.7 m/s with
    A = 24.7 and 4.6 m/s with A = 18.6: kept as measured (v1) it misses, re-wrapped (v2) it matches."""
    ego, amb = 20.0, [24.7, 18.6]
    real = [_cloud([30.0], [0.0], [sn.wrap(-14.0, a)]) for a in amb]
    assert real[0]["doppler_mps"][0] == pytest.approx(10.7) and real[1]["doppler_mps"][0] == pytest.approx(4.6)
    still = cal.ClipMotion(0, {0: np.array([ego, 0.0]), 1: np.array([ego, 0.0])}, {0: 0.0, 1: 0.0},
                           {0: np.zeros(2), 1: np.zeros(2)}, [], [], {})  # fmt: skip
    assert not cal.static_mask_v2(real[0], still.velocity[0], amb[0])[0]  # a mover: never moved, only re-wrapped
    pred = cal.ceiling_cloud_v2(real[0], still, 0, 1, amb[0], amb[1])
    assert pred["range_m"][0] == 30.0 and pred["doppler_mps"][0] == pytest.approx(4.6)
    assert cal.ceiling_counts_v2(real, [ego, ego], amb, still, [1])["ceiling_tp"] == 1
    assert cal.ceiling_counts_v1(real, [ego, ego], amb, cal.RADAR_PERIOD_S, [1])["ceiling_tp"] == 0


def test_gate_gt_carries_the_sensor_velocity_only_when_given() -> None:
    real = _cloud([10.0], [0.0], [-5.0])
    assert "ego_vxy" not in cal.gate_gt(real, 5.0) and cal.gate_gt(real, 5.0)["ego_mps"] == 5.0
    gt = cal.gate_gt(real, 5.0, np.array([5.0, -0.3, 0.1]))
    assert gt["ego_vxy"] == pytest.approx([5.0, -0.3]) and "ego_vxy" not in real
    with pytest.raises(ValueError, match="needs"):
        cal.gate_gt(real, 5.0, [5.0])


def test_gate_gt_rejects_a_non_finite_ego_speed_or_sensor_velocity() -> None:
    real = _cloud([10.0], [0.0], [-5.0])
    with pytest.raises(ValueError, match="ego speed must be finite"):
        cal.gate_gt(real, float("nan"))
    with pytest.raises(ValueError, match="ego speed must be finite"):
        cal.gate_gt(real, float("inf"), [1.0, 0.0])
    with pytest.raises(ValueError, match="sensor velocity .* must be finite"):
        cal.gate_gt(real, 5.0, [float("nan"), 0.0])
    with pytest.raises(ValueError, match="sensor velocity .* must be finite"):
        cal.gate_gt(real, 5.0, [1.0, float("inf")])


def test_gate_gt_drops_a_stale_ego_vxy_when_the_sensor_velocity_is_not_given() -> None:
    """The opt-out (``sensor_velocity=None``) must win even if the input dict already carries ``ego_vxy``."""
    real = {**_cloud([10.0], [0.0], [-5.0]), "ego_vxy": np.array([9.0, 1.0])}
    gt = cal.gate_gt(real, 5.0)
    assert "ego_vxy" not in gt
    assert real["ego_vxy"] == pytest.approx([9.0, 1.0])  # the input dict itself is untouched


def test_gate_velocity_follows_the_shared_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    motion = _still(2, 10.0)
    assert cal.SENSOR_VELOCITY_GATE is True  # the sensor-velocity gate is the default (since 2026-11-23)
    assert cal.gate_velocity(motion, 1) == pytest.approx([10.0, 0.0])
    assert cal.gate_velocity(motion, 1, False) is None
    with pytest.raises(ValueError, match="needs its motion"):
        cal.gate_velocity(motion, 5)
    monkeypatch.setattr(cal, "SENSOR_VELOCITY_GATE", False)  # the opt-out: the pre-2026-11-23 ego-speed gate
    assert cal.gate_velocity(motion, 1) is None
    assert cal.gate_velocity(motion, 1, True) == pytest.approx([10.0, 0.0])


def test_ceiling_v2_gate_uses_the_sensor_velocity_of_the_scored_scan() -> None:
    """Driving 12 m/s with the radar's mount sliding sideways at 1.5 m/s (a turn's yaw rate x lever arm; heading held
    fixed here to isolate the gate). Scan 1 reads a near point 0.4 m/s off its static value: the gate built from the
    sensor's own velocity accepts it (half-width 0.55 m/s at 1.4 m), the boresight-only gate does not (0.25 m/s).
    Every other point is predicted exactly and matches either way."""
    vel, a, dt = np.array([12.0, 1.5]), 24.7, cal.RADAR_PERIOD_S
    world = np.array([[2.0, 0.075], [40.0, 5.0], [80.0, -10.0], [120.0, 3.0]])
    pos = {k: vel * dt * k for k in range(2)}
    real = [_scan(world, 0.0, pos[k], vel, a) for k in range(2)]
    near = int(np.argmin(real[1]["range_m"]))
    assert real[1]["range_m"][near] == pytest.approx(1.4, abs=0.01) and abs(real[1]["azimuth_deg"][near]) < 0.5
    real[1]["doppler_mps"][near] += 0.4
    motion = cal.ClipMotion(0, {0: vel, 1: vel}, {0: 0.0, 1: 0.0}, pos, [], [], {})
    ego = [float(np.hypot(*vel))] * 2
    full = cal.ceiling_counts_v2(real, ego, [a, a], motion, [1])  # the default: the sensor-velocity gate
    scalar = cal.ceiling_counts_v2(real, ego, [a, a], motion, [1], sensor_velocity_gate=False)
    assert (full["ceiling_tp"], scalar["ceiling_tp"]) == (4, 3)
    # the opt-out reproduces the pre-2026-11-23 behaviour exactly: the gate reads ego_mps along the boresight
    pred = cal.ceiling_cloud_v2(real[0], motion, 0, 1, a, a)
    assert scalar["ceiling_tp"] == cal.match_counts(pred, {**real[1], "ego_mps": ego[1]}, a)[0]
    # the model's side, built the documented way, reads the same gate
    gt = cal.gate_gt(real[1], ego[1], cal.gate_velocity(motion, 1, True))
    assert full["ceiling_tp"] == cal.match_counts(pred, gt, a)[0]


def test_rewrap_is_exact_within_half_the_old_ambiguity_of_the_static_value() -> None:
    true = np.linspace(-25.0, 5.0, 61)
    got = cal.rewrap_doppler(sn.wrap(true, 24.7), -15.0, 24.7, 18.6)
    near = np.abs(true + 15.0) < 24.7 / 2
    assert got[near] == pytest.approx(sn.wrap(true[near], 18.6))


def test_ceiling_definitions() -> None:
    assert cal.CEILING_DEFINITIONS == ("ceiling_v1", "ceiling_v2") and cal.DEFAULT_CEILING == "ceiling_v2"


def test_velocity_fit_uses_the_cells_elevation() -> None:
    """Map cells below or above the sensor see the velocity foreshortened by cos(el): fitted without it, vx is biased."""
    az, el, vel, a = (
        np.deg2rad(np.linspace(-50, 50, 200)),
        np.deg2rad(np.linspace(-15, 5, 200)),
        np.array([25.0, 0.4]),
        20.0,
    )
    phase = np.pi * sn.wrap(cal.static_value(np.rad2deg(az), np.rad2deg(el), vel), a) / (a / 2)
    assert cal.fit_sensor_velocity(az, np.sin(phase), np.cos(phase), a, 25.0, el) == pytest.approx(vel, abs=1e-6)
    biased = cal.fit_sensor_velocity(az, np.sin(phase), np.cos(phase), a, 25.0)
    assert biased[0] < vel[0] - 0.05


def test_velocity_fit_refuses_a_single_azimuth() -> None:
    """Map cells all in one column cannot separate forward from sideways speed: no fit (the caller falls back)."""
    az = np.full(40, cal.cell_azimuth_rad(np.array([256]))[0])
    phase = np.pi * sn.wrap(cal.static_value(np.rad2deg(az), 0.0, [20.0, 0.0]), 20.0) / 10.0
    assert cal.fit_sensor_velocity(az, np.sin(phase), np.cos(phase), 20.0, 20.0) is None


def _still(n: int, v: float) -> cal.ClipMotion:
    """Straight-line motion at ``v`` m/s along x, one radar period per scan."""
    pos = {k: np.array([v * cal.RADAR_PERIOD_S * k, 0.0]) for k in range(n)}
    return cal.ClipMotion(0, {k: np.array([v, 0.0]) for k in range(n)}, dict.fromkeys(range(n), 0.0), pos, [], [], {})


def _world_scans(world: np.ndarray, v: float, a: float, n: int) -> list[dict[str, np.ndarray]]:
    return [_scan(world, 0.0, np.array([v * cal.RADAR_PERIOD_S * k, 0.0]), np.array([v, 0.0]), a) for k in range(n)]


def test_persistent_mask_marks_the_points_the_next_scan_sees_again() -> None:
    """A static world seen at 15 m/s: every point of scan 1 is seen again in scan 2, except one that scan 2 drops and a
    clutter point that exists only in scan 1."""
    v, a = 15.0, 20.0
    rng = np.random.default_rng(5)
    world = np.c_[rng.uniform(20, 120, 40), rng.uniform(-20, 20, 40)]
    real = _world_scans(world, v, a, 3)
    drop = 7
    real[2] = {k: np.delete(x, drop) for k, x in real[2].items()}  # scan 2 loses world point 7
    clutter = _cloud([55.0], [-12.0], [9.0])  # a one-scan ghost, nowhere in scan 2
    real[1] = {k: np.concatenate([real[1][k], clutter[k]]) for k in real[1]}
    motion = _still(3, v)
    mask = cal.persistent_mask(real[1], real[2], motion, 1, a, a, v)
    assert mask.shape == (41,)
    assert not mask[drop] and not mask[-1]
    assert mask.sum() == 39
    with pytest.raises(ValueError, match="needs the motion"):
        cal.persistent_mask(real[1], real[2], motion, 2, a, a, v)


def test_persistent_counts_split_matches_and_the_scores_ignore_non_persistent_hits() -> None:
    v, a = 15.0, 20.0
    rng = np.random.default_rng(6)
    world = np.c_[rng.uniform(20, 120, 30), rng.uniform(-20, 20, 30)]
    real = _world_scans(world, v, a, 4)
    clutter = _cloud([60.0], [10.0], [-5.0])
    real[1] = {k: np.concatenate([real[1][k], clutter[k]]) for k in real[1]}  # not persistent, not in scan 0 either
    motion = _still(4, v)
    generated = [dict(r) for r in real]  # a perfect model: it reproduces the clutter too
    got = cal.persistent_counts_v2(real, generated, [v] * 4, [a] * 4, motion, [1, 2, 3])
    dit, ceil = got["dit"], got["ceiling"]
    assert dit["pers_scans"] == 2  # scan 3 has no next scan
    assert dit["pers_ngt"] == ceil["pers_ngt"] == 61 and dit["pers_ngt_p"] == 60
    assert (dit["pers_tp_p"], dit["pers_tp_np"]) == (60, 1)  # the model also hit the clutter: "don't care"
    assert (ceil["pers_tp_p"], ceil["pers_tp_np"]) == (60, 0)  # the previous scan cannot predict the clutter
    s = cal.persistent_scores(dit["pers_ngt_p"], dit["pers_npred"], dit["pers_tp_p"], dit["pers_tp_np"])
    assert float(s["recall"]) == 1.0 and float(s["precision_dc"]) == 1.0 and float(s["f1_dc"]) == 1.0
    c = cal.persistent_scores(ceil["pers_ngt_p"], ceil["pers_npred"], ceil["pers_tp_p"], ceil["pers_tp_np"])
    # scan 2's ceiling carries scan 1's clutter forward, where nothing matches it: a false positive
    assert float(c["recall"]) == 1.0 and float(c["precision_dc"]) == pytest.approx(60 / 61)
    with pytest.raises(ValueError, match="persistent mask has shape"):
        cal.persistent_match_counts(real[1], {**real[1], "ego_mps": v}, np.ones(3, bool), a)


def test_persistent_counts_pass_each_scans_sensor_velocity_to_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    v, a = 15.0, 20.0
    world = np.c_[np.linspace(20, 120, 10), np.linspace(-10, 10, 10)]
    real = _world_scans(world, v, a, 4)
    motion = _still(4, v)
    for k in motion.velocity:  # a distinct (vx, vy) per scan, so the test sees which scan's velocity reached the gate
        motion.velocity[k] = np.array([v, 0.01 * (k + 1)])
    seen: list[tuple[float, ...] | None] = []
    real_match = cal.match

    def spy(pred: dict, gt: dict, ambiguity: float, metric: str = cal.OFFICIAL_METRIC) -> tuple[np.ndarray, np.ndarray]:
        seen.append(None if "ego_vxy" not in gt else tuple(np.round(gt["ego_vxy"], 6)))
        return real_match(pred, gt, ambiguity, metric)

    monkeypatch.setattr(cal, "match", spy)
    on = cal.persistent_counts_v2(real, real, [v] * 4, [a] * 4, motion, [1, 2])  # the default
    # per scored scan t: the persistence match reads scan t + 1's velocity, the model and ceiling sides scan t's
    assert Counter(seen) == Counter([(v, 0.03), (v, 0.02), (v, 0.02), (v, 0.04), (v, 0.03), (v, 0.03)])  # order-free
    seen.clear()
    off = cal.persistent_counts_v2(real, real, [v] * 4, [a] * 4, motion, [1, 2], sensor_velocity_gate=False)
    assert seen == [None] * 6
    assert on == off  # a straight drive with 1-3 cm/s of sideways speed: the gate is the same to the count


def test_persistent_scores_by_hand() -> None:
    s = cal.persistent_scores(60, 100, 20, 10)
    r, p = 20 / 60, 20 / 90
    assert float(s["recall"]) == pytest.approx(r) and float(s["precision_dc"]) == pytest.approx(p)
    assert float(s["f1_dc"]) == pytest.approx(2 * r * p / (r + p))
    assert float(cal.persistent_scores(10, 5, 0, 0)["f1_dc"]) == 0.0

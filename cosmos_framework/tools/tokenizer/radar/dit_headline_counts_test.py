# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.evaluation.tokenizer.radar import calibration as cal
from cosmos_framework.tools.tokenizer.radar import dit_headline_counts as hc
from cosmos_framework.tools.tokenizer.radar import dit_headline_kpi as hk
from cosmos_framework.tools.tokenizer.radar.score_dit_radar_test import _A, _T, _write_dump

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
G = hk.DEFAULT_GATE  # "v": the official gate v2


def test_scored_scans_follow_the_radar_history() -> None:
    assert hc.scored_scans(16, 0) == list(range(1, 13))  # at least one earlier real scan, for the ceiling
    assert hc.scored_scans(16, 3) == list(range(3, 15))
    assert hc.scored_scans(16, 5) is None  # 5 .. 16 does not fit in 16 scans


def test_a_perfect_model_matches_every_point_and_the_files_are_what_the_headline_reads(tmp_path: Path) -> None:
    for seed, generated in ((1, "real"), (3, "noise")):
        _write_dump(tmp_path / "dumps" / generated / f"s{seed}_radar_kpi.npz", seed=seed, generated=generated)
    assert (
        hc.main(
            [str(tmp_path / "dumps"), "--out", str(tmp_path / "counts"), "--motion-cache", str(tmp_path / "motion")]
        )
        == 0
    )
    perfect = json.loads((tmp_path / "counts" / "real" / "s1_radar_kpi.json").read_text())
    noise = json.loads((tmp_path / "counts" / "noise" / "s3_radar_kpi.json").read_text())
    assert set(perfect) == {
        "key",
        "cutoff",
        "gate_metric",
        "doppler_gate_velocity",
        "motion_entry",
        *hk.counter_names(G),
    }
    assert perfect["gate_metric"] == "sn_snrrange_sd" == hk.GATE_METRICS[G]
    assert (
        perfect["doppler_gate_velocity"] == "sensor"
    )  # the default since 2026-11-23; --no-sensor-velocity-gate opts out
    assert perfect["cutoff"] is None  # no calibrated re-decode manifest in the dump directory
    assert perfect["all|scans"] == 12
    assert perfect[f"all|{G}_dit_tp"] == perfect[f"all|{G}_dit_npred"] == perfect[f"all|{G}_dit_ngt"] == 12 * 30
    assert 0 <= noise[f"all|{G}_dit_tp"] < noise[f"all|{G}_dit_ngt"] == 12 * 30
    # model-independent: both dumps carry other real data here, but each ceiling counts its own real points
    for row in (perfect, noise):
        assert (
            row[f"all|{G}_lag1v2_ngt"] == row[f"all|{G}_dit_ngt"]
            and 0 <= row[f"all|{G}_lag1v2_tp"] <= row[f"all|{G}_lag1v2_ngt"]
        )
    rows = hk.load_counts(tmp_path / "counts", hk.DEFAULT_GATE)
    assert rows["drive1_0_1"][f"all|{G}_dit_tp"] == 360


def test_clip_counts_is_the_matching_summed_over_scans() -> None:
    real = {"range_m": np.array([10.0, 20.0]), "azimuth_deg": np.array([0.0, 5.0]), "elevation_deg": np.zeros(2),
            "rcs_dbsm": np.zeros(2), "snr_db": np.full(2, 20.0), "doppler_mps": np.array([-5.0, -4.9])}  # fmt: skip
    one = {k: v[:1] for k, v in real.items()}
    row = hc.clip_counts(
        [real, one],
        [real, real],
        [20.0, 20.0],
        [5.0, 5.0],
        {"tp": 3, "npred": 4, "ngt": 4, "gate": hc.METRIC},
        key="d_1_2",
        sensor_velocity_gate=False,
    )
    assert row == {
        "key": "d_1_2",
        "all|scans": 2.0,
        f"all|{G}_dit_tp": 3.0,
        f"all|{G}_dit_npred": 3.0,
        f"all|{G}_dit_ngt": 4.0,
        f"all|{G}_lag1v2_tp": 3.0,
        f"all|{G}_lag1v2_npred": 4.0,
        f"all|{G}_lag1v2_ngt": 4.0,
    }
    with pytest.raises(ValueError, match="differ in length"):
        hc.clip_counts(
            [real],
            [real, real],
            [20.0],
            [5.0],
            {"tp": 0, "npred": 0, "ngt": 0, "gate": hc.METRIC},
            key="d_1_2",
            sensor_velocity_gate=False,
        )


def test_the_sensor_velocity_gate_is_one_setting_for_both_sides() -> None:
    """A near point ahead of a radar sliding sideways at 1.5 m/s (a turn) reads 0.4 m/s off: matched only when the
    gate follows the sensor velocity; without the velocities the switch refuses rather than score one side the old way."""
    real = {"range_m": np.array([1.4, 40.0]), "azimuth_deg": np.array([0.0, 5.0]), "elevation_deg": np.zeros(2),
            "rcs_dbsm": np.zeros(2), "snr_db": np.full(2, 30.0), "doppler_mps": np.array([-12.0, -11.8])}  # fmt: skip
    gen = {**real, "doppler_mps": real["doppler_mps"] + np.array([0.4, 0.0])}
    ceiling = {"tp": 2, "npred": 2, "ngt": 2, "gate": hc.METRIC}
    off = hc.clip_counts([gen], [real], [24.7], [12.1], ceiling, key="d_1_2", sensor_velocity_gate=False)
    on = hc.clip_counts([gen], [real], [24.7], [12.1], ceiling, key="d_1_2", velocity=[np.array([12.0, 1.5])])
    assert (off[f"all|{G}_dit_tp"], on[f"all|{G}_dit_tp"]) == (1.0, 2.0)
    assert all(isinstance(v, float) for k, v in on.items() if k != "key")  # RadarBench pools every field as a number
    with pytest.raises(ValueError, match="sensor velocity of every scored scan"):
        hc.clip_counts([gen], [real], [24.7], [12.1], ceiling, key="d_1_2")  # the default needs the velocities
    with pytest.raises(ValueError, match="sensor velocity of every scored scan"):  # a missing scan is not ego speed
        hc.clip_counts([gen], [real], [24.7], [12.1], ceiling, key="d_1_2", velocity=[None])


def test_count_files_record_the_doppler_gate_and_the_headline_refuses_to_mix_them(tmp_path: Path) -> None:
    path = tmp_path / "dumps" / "s1_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    off, on = (
        hc.dump_counts(path, motion_cache=tmp_path / "motion", sensor_velocity_gate=False),
        hc.dump_counts(path, motion_cache=tmp_path / "motion"),
    )
    assert off is not None and on is not None
    assert (off["doppler_gate_velocity"], on["doppler_gate_velocity"]) == ("ego_speed", "sensor")
    # same real points on both sides under either gate
    assert on[f"all|{G}_dit_ngt"] == on[f"all|{G}_lag1v2_ngt"] == off[f"all|{G}_dit_ngt"]
    assert (
        hc.main(
            [
                str(tmp_path / "dumps"),
                "--out",
                str(tmp_path / "a"),
                "--no-sensor-velocity-gate",
                "--motion-cache",
                str(tmp_path / "motion"),
            ]
        )
        == 0
    )
    assert (
        hc.main([str(tmp_path / "dumps"), "--out", str(tmp_path / "b"), "--motion-cache", str(tmp_path / "motion")])
        == 0
    )
    assert hk.doppler_gate_velocity(tmp_path / "a") == "ego_speed"
    assert hk.doppler_gate_velocity(tmp_path / "b") == "sensor"
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    for name in ("a", "b"):
        for f in (tmp_path / name).rglob("*.json"):
            (mixed / f"{name}.json").write_text(f.read_text())
    with pytest.raises(ValueError, match="different Doppler gates"):
        hk.doppler_gate_velocity(mixed)


def _gate_pair() -> tuple[dict, dict]:
    """Four real points and a generated scan that gate v1 and gate v2 match differently (half-widths in the comments).

    Gate v2 widens weak returns and narrows strong ones: points 0 and 1 (12 / 20 dB) match only with gate v2, points 2
    and 3 (30 / 38 dB) only with gate v1. Doppler is identical (both gates share it)."""
    real = {"range_m": np.array([10.0, 20.0, 60.0, 100.0]), "azimuth_deg": np.array([0.0, 5.0, -10.0, 20.0]),
            "elevation_deg": np.zeros(4), "rcs_dbsm": np.zeros(4), "snr_db": np.array([12.0, 20.0, 30.0, 38.0]),
            "doppler_mps": np.array([-5.0, -4.9, -4.5, -4.0])}  # fmt: skip
    generated = {k: v.copy() for k, v in real.items()}
    generated["range_m"] += [2.8, 0.0, 0.55, 0.0]  # range half-width v1 / v2: 2.674 / 2.964 m, 0.600 / 0.500 m
    generated["azimuth_deg"] += [0.0, 1.9, 0.0, 1.2]  # azimuth half-width v1 / v2: 1.719 / 2.019 deg, 1.596 / 0.752 deg
    return generated, real


def test_the_official_gate_is_gate_v2_and_gate_v1_is_unchanged_by_name() -> None:
    """Golden counts: the default (gate v2, prefix v) and gate v1 by name (prefix s) on the same scans."""
    generated, real = _gate_pair()
    zero = {"tp": 0, "npred": 4, "ngt": 4}
    assert hc.METRIC == "sn_snrrange_sd" and hc.GATE_PREFIXES == {"sn_snrrange_sd": "v", "sn_osnr_sd": "s"}
    v2 = hc.clip_counts(
        [generated], [real], [20.0], [5.0], {**zero, "gate": "sn_snrrange_sd"}, key="d_1_2", sensor_velocity_gate=False
    )
    v1 = hc.clip_counts(
        [generated],
        [real],
        [20.0],
        [5.0],
        {**zero, "gate": "sn_osnr_sd"},
        key="d_1_2",
        metric="sn_osnr_sd",
        sensor_velocity_gate=False,
    )
    # a ceiling counted with the other gate, or one that does not say, is never written under this gate's counters
    for ceiling in (zero, {**zero, "gate": "sn_osnr_sd"}):
        with pytest.raises(ValueError, match="the ceiling counts were counted with the gate"):
            hc.clip_counts([generated], [real], [20.0], [5.0], ceiling, key="d_1_2", sensor_velocity_gate=False)
    assert v2 == {"key": "d_1_2", "all|scans": 1.0, "all|v_dit_tp": 2.0, "all|v_dit_npred": 4.0, "all|v_dit_ngt": 4.0,
                  "all|v_lag1v2_tp": 0.0, "all|v_lag1v2_npred": 4.0, "all|v_lag1v2_ngt": 4.0}  # fmt: skip
    assert v1 == {"key": "d_1_2", "all|scans": 1.0, "all|s_dit_tp": 2.0, "all|s_dit_npred": 4.0, "all|s_dit_ngt": 4.0,
                  "all|s_lag1v2_tp": 0.0, "all|s_lag1v2_npred": 4.0, "all|s_lag1v2_ngt": 4.0}  # fmt: skip
    gt = {**real, "ego_mps": 5.0}
    assert sorted(cal.match(generated, gt, 20.0)[0]) == [0, 1]  # the default gate
    assert sorted(cal.match(generated, gt, 20.0, "sn_osnr_sd")[0]) == [2, 3]
    with pytest.raises(ValueError, match="no headline counter prefix for the gate 'sn_k3_noel'"):
        hc.clip_counts(
            [generated],
            [real],
            [20.0],
            [5.0],
            {**zero, "gate": "sn_k3_noel"},
            key="d_1_2",
            metric="sn_k3_noel",
            sensor_velocity_gate=False,
        )


def test_gate_v1_count_files_are_written_by_name_and_read_with_their_prefix(tmp_path: Path) -> None:
    _write_dump(tmp_path / "dumps" / "s3_radar_kpi.npz", seed=3, generated="noise")
    assert (
        hc.main([str(tmp_path / "dumps"), "--out", str(tmp_path / "v2"), "--motion-cache", str(tmp_path / "motion")])
        == 0
    )
    assert (
        hc.main(
            [
                str(tmp_path / "dumps"),
                "--out",
                str(tmp_path / "v1"),
                "--gate-metric",
                "sn_osnr_sd",
                "--motion-cache",
                str(tmp_path / "motion"),
            ]
        )
        == 0
    )
    v2, v1 = (json.loads((tmp_path / d / "s3_radar_kpi.json").read_text()) for d in ("v2", "v1"))
    assert (v2["gate_metric"], v1["gate_metric"]) == ("sn_snrrange_sd", "sn_osnr_sd")
    assert set(v1) == {"key", "cutoff", "gate_metric", "doppler_gate_velocity", "motion_entry", *hk.counter_names("s")}
    assert v1 == {**hc.dump_counts(tmp_path / "dumps" / "s3_radar_kpi.npz", "sn_osnr_sd", motion_cache=tmp_path / "motion"), "cutoff": None,
                  "gate_metric": "sn_osnr_sd"}  # fmt: skip
    assert hk.load_counts(tmp_path / "v1", "s") and hk.load_counts(tmp_path / "v2", G)
    with pytest.raises(ValueError, match="pass --gate s"):  # gate v1 files are never read as gate v2
        hk.load_counts(tmp_path / "v1", G)
    # both sides move with the gate: the real points are the same, the matches are not forced to be
    assert v1["all|s_dit_ngt"] == v2[f"all|{G}_dit_ngt"] == v1["all|s_lag1v2_ngt"] == v2[f"all|{G}_lag1v2_ngt"]


def test_the_ceiling_needs_the_map_control_raster(tmp_path: Path) -> None:
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    data = {k: v for k, v in np.load(path).items() if not k.startswith("row0_")}
    data["labels"] = np.array(["real radar target", "decoded clean tokens", "generated (guidance 1)"])
    for i in range(3):
        data[f"row{i}_index"], data[f"row{i}_values"] = data.pop(f"row{i + 1}_index"), data.pop(f"row{i + 1}_values")
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="map control raster"):
        hc.dump_counts(path, motion_cache=tmp_path / "motion")


def test_a_refused_ego_file_does_not_time_the_ceiling(tmp_path: Path) -> None:
    """Scan times come from the ego file only when the loader accepts it for this dump."""
    path = tmp_path / "s1_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    plain = hc.dump_counts(path, motion_cache=tmp_path / "motion")
    stale = {"key": "drive9_0_1", "ego_sensor": [5.0] * 16, "sensor_timestamp_us": [k * 400_000 for k in range(16)]}
    path.with_name("s1_radar_kpi.ego.json").write_text(json.dumps(stale))  # another clip's file: refused
    assert hc.dump_counts(path, motion_cache=tmp_path / "motion") == plain


def test_a_dump_without_measured_ego_speed_gets_no_counts(tmp_path: Path) -> None:
    """The loader fills zeros for a missing ego speed; the gate and the ceiling would then use the wrong speed."""
    path = tmp_path / "s1_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    assert hc.dump_counts(path, motion_cache=tmp_path / "motion") is not None
    assert hc.main([str(tmp_path), "--out", str(tmp_path / "counts"), "--motion-cache", str(tmp_path / "motion")]) == 0
    assert len(list((tmp_path / "counts").rglob("*.json"))) == 1
    data = {k: v for k, v in np.load(path).items() if k != "radar_ego_speed"}
    np.savez_compressed(path, **data)
    assert hc.dump_counts(path, motion_cache=tmp_path / "motion") is None
    assert hc.main([str(tmp_path), "--out", str(tmp_path / "counts"), "--motion-cache", str(tmp_path / "motion")]) == 0
    # skipped, as RadarBench's exporter skips it, and the earlier run's file for it is gone
    assert not list((tmp_path / "counts").rglob("*.json"))


def test_count_files_of_dumps_that_are_gone_stop_the_run(tmp_path: Path) -> None:
    for seed in (1, 3):
        _write_dump(tmp_path / "dumps" / f"s{seed}_radar_kpi.npz", seed=seed, generated="real")
    assert (
        hc.main(
            [str(tmp_path / "dumps"), "--out", str(tmp_path / "counts"), "--motion-cache", str(tmp_path / "motion")]
        )
        == 0
    )
    (tmp_path / "dumps" / "s3_radar_kpi.npz").unlink()
    with pytest.raises(SystemExit):  # its count file would still be read by the headline
        hc.main(
            [str(tmp_path / "dumps"), "--out", str(tmp_path / "counts"), "--motion-cache", str(tmp_path / "motion")]
        )
    (tmp_path / "counts" / "s3_radar_kpi.json").unlink()
    assert (
        hc.main(
            [str(tmp_path / "dumps"), "--out", str(tmp_path / "counts"), "--motion-cache", str(tmp_path / "motion")]
        )
        == 0
    )


def test_each_count_file_records_the_cutoff_of_its_dumps(tmp_path: Path) -> None:
    """A calibrated re-decode directory's MANIFEST.json gives the cut-off every count file records."""
    _write_dump(tmp_path / "dumps" / "s1_radar_kpi.npz", seed=1, generated="real")
    manifest = {"mode": "density", "tau": 0.214, "cutoff_rule": "density-matched tau* on the calibration set"}
    manifest["calibration"] = {"desc": "calibration clips", "clips": 64}
    (tmp_path / "dumps" / "MANIFEST.json").write_text(json.dumps(manifest))
    assert (
        hc.main(
            [str(tmp_path / "dumps"), "--out", str(tmp_path / "counts"), "--motion-cache", str(tmp_path / "motion")]
        )
        == 0
    )
    row = json.loads((tmp_path / "counts" / "s1_radar_kpi.json").read_text())
    assert row["cutoff"] == {
        "mode": "density",
        "tau": 0.214,
        "rule": "density-matched tau* on the calibration set",
        "calibration_set": "calibration clips",
        "calibration_clips": 64,
        "edge": None,  # the manifest records no grid edge for this tau*
    }
    assert hk.load_counts(tmp_path / "counts", hk.DEFAULT_GATE)  # the headline scorer reads the files as before


# ----------------------------------------------------------------------------------------------- one motion per clip
# The ceiling is a property of the real clip. The map control raster is not the same for every arm: the plain map column
# and the track-fit column give the same clip different fitted velocities, so a ceiling fitted per dump is arm-dependent.

_EGO_MPS = 5.0
_CAMERA_FAN_ROWS, _CAMERA_FAN_COLS = np.arange(100, 300, 10), np.arange(300, 700, 20)


def _control_raster(lateral_mps: float) -> tuple[np.ndarray, np.ndarray]:
    """A control raster of a static world seen from a sensor moving ``(5, lateral_mps)`` m/s: the map column."""
    sn = hc.sn
    rows, cols = np.meshgrid(_CAMERA_FAN_ROWS, _CAMERA_FAN_COLS, indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()
    az = np.rad2deg(hc.cal.cell_azimuth_rad(cols))
    elevation_norm = np.zeros(len(rows))
    el = sn.denorm(elevation_norm, "elevation")
    doppler = hc.cal.static_value(az, el, (_EGO_MPS, lateral_mps))
    phase = doppler / (_A / 2) * np.pi
    index = np.concatenate([np.c_[np.full(len(rows), t), rows, cols] for t in range(_T)])
    one = np.c_[elevation_norm, np.zeros(len(rows)), np.zeros(len(rows)), np.sin(phase), np.cos(phase)]
    return index.astype(np.int16), np.concatenate([one] * _T).astype(np.float16)


def _arm_dump(path: Path, lateral_mps: float) -> Path:
    """The same real clip (seed 1, key ``drive1_0_1``) as one arm's dump, with that arm's control column."""
    _write_dump(path, seed=1, generated="real")
    data = dict(np.load(path))
    control = next(i for i, label in enumerate(data["labels"]) if "control" in str(label))
    data[f"row{control}_index"], data[f"row{control}_values"] = _control_raster(lateral_mps)
    np.savez_compressed(path, **data)
    return path


def _velocities(motion: hc.cal.ClipMotion, scans: list[int]) -> np.ndarray:
    return np.array([motion.velocity[t] for t in scans])


def test_the_plain_and_the_track_fit_column_fit_different_motion_for_the_same_clip(tmp_path: Path) -> None:
    plain, track_fit = _arm_dump(tmp_path / "plain.npz", 0.0), _arm_dump(tmp_path / "trackfit.npz", 0.8)
    scans = hc.scored_scans(_T, 3)
    assert scans is not None
    motions = []
    for path in (plain, track_fit):
        sample = hc.sdr.load_sample(path)
        assert sample is not None
        motions.append(hc.clip_motion_for(path, sample, scans))
    v_plain, v_track = _velocities(motions[0], scans), _velocities(motions[1], scans)
    np.testing.assert_allclose(v_plain[:, 1], 0.0, atol=0.05)
    np.testing.assert_allclose(v_track[:, 1], 0.8, atol=0.05)  # the column's own lateral speed, not the plain one


def test_with_a_motion_cache_every_arm_is_scored_against_the_same_ceiling(tmp_path: Path) -> None:
    plain, track_fit = _arm_dump(tmp_path / "plain.npz", 0.0), _arm_dump(tmp_path / "trackfit.npz", 0.8)
    cache = tmp_path / "motion"
    first = hc.dump_counts(plain, motion_cache=cache)  # the plain-map arm writes the clip's motion
    assert first is not None and len(list(cache.rglob("*.json"))) == 1
    second = hc.dump_counts(track_fit, motion_cache=cache)  # the track-fit arm reads it, not its own column
    assert second is not None and len(list(cache.rglob("*.json"))) == 1
    ceiling = [k for k in first if k.startswith(f"all|{G}_lag1v2_")]
    assert ceiling and {k: second[k] for k in ceiling} == {k: first[k] for k in ceiling}
    own = hc.dump_counts(track_fit, motion_cache=tmp_path / "own")  # a cache of its own: fitted to its own column
    assert own is not None and {k: own[k] for k in ceiling} != {k: first[k] for k in ceiling}
    # a clip's cached motion equals what its raster gives in a fresh cache
    assert first == hc.dump_counts(plain, motion_cache=tmp_path / "fresh")
    sample = hc.sdr.load_sample(track_fit)
    assert sample is not None
    scans = hc.scored_scans(_T, 3)
    assert scans is not None
    cached = hc.clip_motion_for(track_fit, sample, scans, cache)
    uncached = hc.clip_motion_for(track_fit, sample, scans)
    np.testing.assert_allclose(_velocities(cached, scans)[:, 1], 0.0, atol=0.05)
    np.testing.assert_allclose(_velocities(uncached, scans)[:, 1], 0.8, atol=0.05)


def test_with_a_motion_cache_every_arm_gets_the_same_sensor_velocity_doppler_width(tmp_path: Path) -> None:
    """Two arms of one clip whose control rasters fit different motions get the same Doppler gate with the cache: the
    model's side reads the clip's cached velocity, not the arm's own column, so every counter (model side and ceiling)
    is the same and both count files say they were scored with the sensor velocity."""
    plain, track_fit = _arm_dump(tmp_path / "plain.npz", 0.0), _arm_dump(tmp_path / "trackfit.npz", 0.8)
    cache = tmp_path / "motion"
    first = hc.dump_counts(plain, motion_cache=cache, sensor_velocity_gate=True)
    second = hc.dump_counts(track_fit, motion_cache=cache, sensor_velocity_gate=True)
    assert first is not None and second is not None
    assert first == second
    assert first[hc.cal.DOPPLER_GATE_VELOCITY_FIELD] == hc.cal.DOPPLER_GATE_VELOCITY[True]
    opt_out = hc.dump_counts(track_fit, motion_cache=cache, sensor_velocity_gate=False)
    assert opt_out is not None and opt_out[hc.cal.DOPPLER_GATE_VELOCITY_FIELD] == hc.cal.DOPPLER_GATE_VELOCITY[False]


def test_a_cached_motion_round_trips_and_is_checked_against_the_scored_scans(tmp_path: Path) -> None:
    path = _arm_dump(tmp_path / "plain.npz", 0.3)
    sample = hc.sdr.load_sample(path)
    assert sample is not None
    scans = hc.scored_scans(_T, 3)
    assert scans is not None
    motion = hc.clip_motion_for(path, sample, scans, tmp_path / "motion")
    (file,) = (tmp_path / "motion").rglob("*.json")
    loaded = hc.load_motion(file)
    assert loaded.first == 0 and sorted(loaded.velocity) == list(range(_T))
    np.testing.assert_array_equal(_velocities(loaded, scans), _velocities(motion, scans))
    assert loaded.heading == motion.heading and loaded.interval_source == motion.interval_source
    # a cache entry that starts after the first scan the ceiling needs is refused, not silently re-fitted
    record = json.loads(file.read_text())
    record["first"] = 5
    file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="does not cover"):
        hc.clip_motion_for(path, sample, scans, tmp_path / "motion")


def test_the_cache_identity_is_the_clip_and_its_scan_times_not_the_raster(tmp_path: Path) -> None:
    a = hc.motion_cache_file(tmp_path, "k", {"source": "sensor", "scan_index": [1, 2], "sensor_timestamp_us": [10, 20]})
    assert a == hc.motion_cache_file(
        tmp_path, "k", {"source": "sensor", "scan_index": [1, 2], "sensor_timestamp_us": [10, 20], "url": "other"}
    )
    assert a != hc.motion_cache_file(
        tmp_path, "k", {"source": "sensor", "scan_index": [1, 3], "sensor_timestamp_us": [10, 20]}
    )
    assert a != hc.motion_cache_file(
        tmp_path, "k2", {"source": "sensor", "scan_index": [1, 2], "sensor_timestamp_us": [10, 20]}
    )
    assert a.parent == tmp_path / "k"


def test_main_writes_one_motion_per_clip_with_a_motion_cache(tmp_path: Path) -> None:
    _arm_dump(tmp_path / "dumps" / "plain" / "s1_radar_kpi.npz", 0.0)
    _arm_dump(tmp_path / "dumps" / "trackfit" / "s1_radar_kpi.npz", 0.8)
    for arm in ("plain", "trackfit"):  # plain first: its raster is the clip's motion
        args = [str(tmp_path / "dumps" / arm), "--out", str(tmp_path / "counts" / arm)]
        assert hc.main([*args, "--motion-cache", str(tmp_path / "motion")]) == 0
    assert len(list((tmp_path / "motion").rglob("*.json"))) == 1
    rows = [json.loads((tmp_path / "counts" / arm / "s1_radar_kpi.json").read_text()) for arm in ("plain", "trackfit")]
    assert {k: v for k, v in rows[0].items() if "lag1v2" in k} == {k: v for k, v in rows[1].items() if "lag1v2" in k}


def test_a_cache_entry_that_would_be_written_into_a_protected_directory_is_refused_but_hits_are_read(
    tmp_path: Path,
) -> None:
    path = _arm_dump(tmp_path / "plain.npz", 0.0)
    protected, cache = tmp_path / "published", tmp_path / "motion"
    (protected / "store").mkdir(parents=True)
    cache.mkdir()
    (cache / "drive1_0_1").symlink_to(protected / "store", target_is_directory=True)  # a clip folder linked in
    sample = hc.sdr.load_sample(path)
    assert sample is not None
    scans = hc.scored_scans(_T, 3)
    assert scans is not None
    with pytest.raises(ValueError, match="resolves into"):
        hc.clip_motion_for(path, sample, scans, cache, no_write_under=[protected])
    assert not list((protected / "store").iterdir())
    (cache / "drive1_0_1").unlink()  # a dangling link is followed too
    (cache / "drive1_0_1").symlink_to(protected / "later" / "deeper", target_is_directory=True)
    with pytest.raises(ValueError, match="resolves into"):
        hc.clip_motion_for(path, sample, scans, cache, no_write_under=[protected])
    assert not (protected / "later").exists()
    (cache / "drive1_0_1").unlink()  # an ordinary cache folder is written, and then read through the link
    hc.clip_motion_for(path, sample, scans, cache, no_write_under=[protected])
    (file,) = cache.rglob("*.json")
    (protected / "store" / "drive1_0_1").mkdir()
    file.rename(protected / "store" / "drive1_0_1" / file.name)
    (cache / "drive1_0_1").rmdir()
    (cache / "drive1_0_1").symlink_to(protected / "store" / "drive1_0_1", target_is_directory=True)
    assert hc.clip_motion_for(path, sample, scans, cache, no_write_under=[protected]) is not None  # read-only hit


def test_the_first_writer_wins_and_a_later_fit_of_the_clip_reads_its_motion(tmp_path: Path) -> None:
    """Two dumps of one clip that both miss the cache (parallel workers) end up with the same motion."""
    plain, track_fit = _arm_dump(tmp_path / "plain.npz", 0.0), _arm_dump(tmp_path / "trackfit.npz", 0.8)
    scans = hc.scored_scans(_T, 3)
    assert scans is not None
    samples = [hc.sdr.load_sample(p) for p in (plain, track_fit)]
    assert all(s is not None for s in samples)
    cache = tmp_path / "motion"
    own = [hc.clip_motion_for(p, s, scans) for p, s in zip((plain, track_fit), samples, strict=True)]  # type: ignore[arg-type]
    file = hc.motion_cache_file(cache, "drive1_0_1", {})
    assert hc.store_motion(file, own[0]) is True
    assert hc.store_motion(file, own[1]) is False  # the loser of the race leaves the first file alone ...
    assert not list(file.parent.glob("*.tmp"))
    loaded = hc.load_motion(file)
    np.testing.assert_array_equal(_velocities(loaded, scans), _velocities(own[0], scans))  # ... and reads it
    assert hc.clip_motion_for(track_fit, samples[1], scans, cache) is not None  # type: ignore[arg-type]
    np.testing.assert_allclose(
        _velocities(hc.clip_motion_for(track_fit, samples[1], scans, cache), scans)[:, 1], 0.0, atol=0.05
    )  # type: ignore[arg-type]


def test_a_read_only_cache_refuses_a_clip_it_does_not_hold_and_a_key_cannot_leave_the_cache(tmp_path: Path) -> None:
    path = _arm_dump(tmp_path / "plain.npz", 0.0)
    sample = hc.sdr.load_sample(path)
    scans = hc.scored_scans(_T, 3)
    assert sample is not None and scans is not None
    with pytest.raises(FileNotFoundError, match="no cached motion"):
        hc.clip_motion_for(path, sample, scans, tmp_path / "motion", require_cached=True)
    assert not (tmp_path / "motion").exists()
    for key in ("../escape", "a/b", "a\\b", "/abs", "", "x..y", "."):
        with pytest.raises(ValueError, match="clip key"):
            hc.motion_cache_file(tmp_path, key, {})


def test_a_motion_cache_inside_the_count_directory_is_refused(tmp_path: Path) -> None:
    _write_dump(tmp_path / "dumps" / "s1_radar_kpi.npz", seed=1, generated="real")
    with pytest.raises(SystemExit):
        hc.main(
            [
                str(tmp_path / "dumps"),
                "--out",
                str(tmp_path / "counts"),
                "--motion-cache",
                str(tmp_path / "counts" / "m"),
            ]
        )


def test_sensor_mode_requires_the_motion_cache_and_every_arm_then_scores_identically(tmp_path: Path) -> None:
    """Without a cache each arm would fit its own raster (identical predictions score differently), so the counting
    tool refuses; with one, two arms of a clip whose control rasters differ get identical counts and entry hashes."""
    plain, track_fit = _arm_dump(tmp_path / "plain.npz", 0.0), _arm_dump(tmp_path / "trackfit.npz", 0.8)
    with pytest.raises(ValueError, match="needs --motion-cache"):
        hc.dump_counts(plain)
    with pytest.raises(ValueError, match="needs --motion-cache"):
        hc.dump_counts(plain, sensor_velocity_gate=True)
    with pytest.raises(SystemExit):  # the CLI flag is required in sensor mode (the default)
        hc.main([str(tmp_path), "--out", str(tmp_path / "counts")])
    cache = tmp_path / "motion"
    first, second = (hc.dump_counts(p, motion_cache=cache) for p in (plain, track_fit))
    assert first is not None and second is not None
    assert first == second  # every counter, the gate label and the recorded entry (id and SHA-256)
    entry = first[hc.cal.MOTION_ENTRY_FIELD]
    assert set(entry) == {"id", "sha256"} and len(list(cache.rglob("*.json"))) == 1


def test_the_ego_speed_opt_out_runs_without_a_motion_cache_as_before(tmp_path: Path) -> None:
    """``--no-sensor-velocity-gate`` reproduces the pre-2026-11-23 numbers, which fitted each dump's own raster: the
    cache stays optional there (dump_counts and the CLI), the count file records no cache entry, and its numbers equal
    those of a cache filled from the same dump."""
    plain = _arm_dump(tmp_path / "dumps" / "plain_radar_kpi.npz", 0.0)
    no_cache = hc.dump_counts(plain, sensor_velocity_gate=False)
    assert no_cache is not None and hc.cal.MOTION_ENTRY_FIELD not in no_cache
    cached = hc.dump_counts(plain, motion_cache=tmp_path / "motion", sensor_velocity_gate=False)
    assert cached is not None
    assert no_cache == {k: v for k, v in cached.items() if k != hc.cal.MOTION_ENTRY_FIELD}
    out = tmp_path / "counts"
    assert hc.main([str(tmp_path / "dumps"), "--out", str(out), "--no-sensor-velocity-gate"]) == 0
    written = json.loads(next(out.rglob("*.json")).read_text())
    assert written[hc.cal.DOPPLER_GATE_VELOCITY_FIELD] == hc.cal.DOPPLER_GATE_VELOCITY[False]
    assert hc.cal.MOTION_ENTRY_FIELD not in written


def test_a_dump_with_other_timing_names_another_cache_entry_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The entry id hashes the ego file's time base and scan timing. An arm whose timing sidecar differs (or was
    refused) gets another entry fitted to its own raster; the recorded hashes differ and a warning is printed."""
    a, b = _arm_dump(tmp_path / "a.npz", 0.0), _arm_dump(tmp_path / "b.npz", 0.8)
    cache = tmp_path / "motion"
    first = hc.dump_counts(a, motion_cache=cache)
    timing = {
        "key": "drive1_0_1",
        "source": "sensor",
        "scan_index": list(range(_T)),
        "sensor_timestamp_us": [k * 40_000 for k in range(_T)],
    }
    b.with_name("b.ego.json").write_text(json.dumps(timing))
    capsys.readouterr()
    second = hc.dump_counts(b, motion_cache=cache)
    assert first is not None and second is not None
    assert len(list(cache.rglob("*.json"))) == 2
    assert first[hc.cal.MOTION_ENTRY_FIELD]["sha256"] != second[hc.cal.MOTION_ENTRY_FIELD]["sha256"]
    assert "already has cache entries" in capsys.readouterr().err

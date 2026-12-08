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

"""The real-DiT radar scorer on synthetic ``*_radar_kpi.npz`` dumps (the EveryNDrawSample radar KPI dump format)."""

from __future__ import annotations

import json
import os
import sys
import weakref
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.tools.tokenizer.radar import score_dit_radar as sdr

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_T, _H, _W = 16, 64, 64
_A = 20.0  # Doppler ambiguity (m/s)


def _scan_points(rng: np.random.Generator, n: int) -> np.ndarray:
    """``[n, 5]`` normalised channels (elevation, snr, rcs, sin, cos) of points with a defined Doppler phase."""
    phase = rng.uniform(-np.pi, np.pi, n)
    return np.c_[rng.uniform(-1, 1, (n, 3)), np.sin(phase), np.cos(phase)].astype(np.float16)


def _row(rng: np.random.Generator, per_scan: int = 30) -> tuple[np.ndarray, np.ndarray]:
    index, values = [], []
    for t in range(_T):
        cells = rng.choice(_H * _W, per_scan, replace=False)
        index.append(np.c_[np.full(per_scan, t), cells // _W, cells % _W])
        values.append(_scan_points(rng, per_scan))
    return np.concatenate(index).astype(np.int16), np.concatenate(values)


def _write_dump(path: Path, *, seed: int, generated: str, prefix: int = 3, per_scan: int = 30) -> None:
    """One drawn joint sample. ``generated`` = "real" (a perfect DiT) or "noise" (unrelated points)."""
    rng = np.random.default_rng(seed)
    control, real = _row(rng, per_scan), _row(rng, per_scan)
    gen = real if generated == "real" else _row(rng, per_scan)
    payload = {
        "labels": np.array(
            ["map control signal", "real radar target", "decoded clean tokens", "generated (guidance 1)"]
        ),
        "shape": np.array([_T, _H, _W], dtype=np.int32),
        "true_a": np.full(_T, _A, dtype=np.float32),
        "condition_frames": np.arange(prefix, dtype=np.int32),
        "key": np.array(f"drive{seed}_0_1"),
        "radar_ego_speed": np.full(_T, 5.0 if seed % 2 else 0.0, dtype=np.float32),
    }
    for i, (index, values) in enumerate((control, real, real, gen)):
        payload[f"row{i}_index"] = index
        payload[f"row{i}_values"] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _samples(tmp_path: Path, generated: str, n: int = 6) -> list[dict]:
    for k in range(n):
        _write_dump(tmp_path / generated / "Iter000000500" / f"s{k}_radar_kpi.npz", seed=k, generated=generated)
    files = sorted((tmp_path / generated).rglob("*_radar_kpi.npz"))
    return [sdr.load_sample(f) for f in files]


def test_load_sample_reads_the_dump_rows(tmp_path: Path) -> None:
    (sample,) = _samples(tmp_path, "real", n=1)
    assert sample["iteration"] == 500
    assert sample["real"].shape == (6, _T, _H, _W)
    assert sample["cond"] == [0, 1, 2]
    assert sample["ego_known"] and sample["ego_sensor"] is None
    np.testing.assert_array_equal(sample["real"], sample["clean"])
    assert int(sample["real"][5].sum()) == 30 * _T


def test_load_sample_skips_dumps_without_one_real_and_one_clean_row(tmp_path: Path) -> None:
    path = tmp_path / "x_radar_kpi.npz"
    _write_dump(path, seed=0, generated="real")
    data = dict(np.load(path))
    data["labels"] = np.array(["map control signal", "real radar target", "generated", "generated (guidance 1)"])
    np.savez_compressed(path, **data)
    assert sdr.load_sample(path) is None


def test_sensor_time_sidecar_replaces_the_host_ego_speed_per_scan(tmp_path: Path) -> None:
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    sensor = [None] + [7.0] * (_T - 1)
    (tmp_path / "s_radar_kpi.ego.json").write_text(json.dumps({"key": "drive1_0_1", "ego_sensor": sensor}))
    sample = sdr.load_sample(path)
    assert sample["ego_fallback"] == 1 and not sample["ego_sidecar_rejected"]
    np.testing.assert_allclose(sample["ego_sensor"], [5.0] + [7.0] * (_T - 1))


@pytest.mark.parametrize(
    ("meta", "reason"),
    [
        ({}, "no key"),
        ({"key": "drive9_0_1"}, "dump key"),
        ({"key": "drive1_0_1", "url": "shard_b.tar", "source": "sensor"}, "dump url"),
        ({"key": "drive1_0_1"}, "does not record its source url and time base"),  # a minimal file: not tied to the dump
        ({"key": "drive1_0_1", "url": "shard_a.tar"}, "does not record its source url and time base"),
        (
            {
                "key": "drive1_0_1",
                "url": "shard_a.tar",
                "source": "sensor",
                "radar_frame_indices": list(range(1, _T + 1)),
            },
            "radar_frame_indices",
        ),
        (
            {"key": "drive1_0_1", "url": "shard_a.tar", "source": "sensor", "host_timestamp_us": [0] * (_T - 1)},
            "scan timestamps",
        ),
    ],
)
def test_a_sidecar_of_another_dump_is_refused(tmp_path: Path, meta: dict, reason: str, capsys) -> None:
    """A stale sidecar (written for an earlier dump of the same file name) is not used, even at the same length."""
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    data = dict(np.load(path))
    data["url"] = np.array("shard_a.tar")
    data["radar_frame_indices"] = np.arange(_T, dtype=np.float32)
    np.savez_compressed(path, **data)
    (tmp_path / "s_radar_kpi.ego.json").write_text(json.dumps({**meta, "ego_sensor": [7.0] * _T}))
    sample = sdr.load_sample(path)
    assert sample["ego_sidecar_rejected"] and sample["ego_sensor"] is None
    assert reason in capsys.readouterr().err
    assert sdr.score([sample])["ego_sidecar_rejected"] == 1


def test_a_matching_sidecar_with_full_identity_is_used(tmp_path: Path) -> None:
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    data = dict(np.load(path))
    data["url"] = np.array("shard_a.tar")
    data["radar_frame_indices"] = np.arange(_T, dtype=np.float32)
    data["radar_ego_speed"] = np.full(_T, 7.0, dtype=np.float32)  # a sensor-time dump: the file reproduces its speeds
    np.savez_compressed(path, **data)
    meta = {"key": "drive1_0_1", "url": "shard_a.tar", "source": "sensor", "radar_frame_indices": list(range(_T)),
            "host_timestamp_us": list(range(_T)), "ego_sensor": [7.0] * _T}  # fmt: skip
    (tmp_path / "s_radar_kpi.ego.json").write_text(json.dumps(meta))
    sample = sdr.load_sample(path)
    assert not sample["ego_sidecar_rejected"]
    np.testing.assert_allclose(sample["ego_sensor"], [7.0] * _T)
    assert "ego_sidecar_rejected" not in sdr.score([sample])


def test_a_perfect_dit_scores_like_the_tokenizer_ceiling(tmp_path: Path) -> None:
    result = sdr.score(_samples(tmp_path, "real"))
    assert result["samples"] == 6 and result["ego_time"] == "host"
    for radius in (0, 2):
        assert result["dit"][f"occ_r{radius}"]["f1"] == pytest.approx(1.0)
        assert result["recon"][f"occ_r{radius}"]["f1"] == pytest.approx(1.0)
        assert result["copy"][f"occ_r{radius}"]["f1"] < 0.5
        assert result["dit_skill"][f"occ_r{radius}"] == pytest.approx(1.0)
    points = result["dit"]["points"]
    assert points["joint_r2_v0.3"]["f1"] == pytest.approx(1.0)
    assert points["occ_one_to_one_r2"]["f1"] == pytest.approx(1.0)
    assert points["point_counts"]["n_pred"] == points["point_counts"]["n_ref"] == 6 * sdr.SCORED_SCANS * 30
    assert "occ_r0/all" in result["bootstrap"]


def test_an_unrelated_dit_scores_near_zero(tmp_path: Path) -> None:
    result = sdr.score(_samples(tmp_path, "noise"))
    assert result["dit"]["occ_r0"]["f1"] < 0.05
    assert result["dit"]["points"]["joint_r2_v0.3"]["f1"] < result["dit"]["points"]["occ_one_to_one_r2"]["f1"]
    assert result["dit_skill"]["occ_r0"] < 0.1


def test_point_counts_one_to_one_within_two_cells_and_0p3_mps() -> None:
    ref = np.zeros((6, 1, _H, _W), np.float32)
    pred = np.zeros_like(ref)
    a = np.array([_A])

    def put(clip: np.ndarray, r: int, c: int, velocity: float) -> None:
        phase = 2 * np.pi * velocity / _A  # radial_velocity = atan2(sin, cos) / pi * A / 2
        clip[:, 0, r, c] = [0.0, 0.0, 0.0, np.sin(phase), np.cos(phase), 1.0]

    put(ref, 10, 10, 3.0)
    put(ref, 30, 30, -4.0)
    put(pred, 12, 11, 3.2)  # 2 cells away, |dv| 0.2: joint match
    put(pred, 31, 30, -3.0)  # 1 cell away, |dv| 1.0: occupancy match only
    put(pred, 50, 50, 0.0)  # unmatched
    counts = sdr._point_counts(pred, ref, a)
    assert (counts["n_pred"], counts["n_ref"]) == (3, 2)
    assert counts["occ_matched"] == 2
    assert counts["joint_matched"] == 1


def test_a_run_with_only_short_windows_scores_nothing_instead_of_crashing(tmp_path: Path) -> None:
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real", prefix=_T - 4)  # 4 scans after the prefix, fewer than SCORED_SCANS
    result = sdr.score([sdr.load_sample(path)])
    assert result["scored_windows"] == 0 and result["samples"] == 1


def test_sensor_time_keeps_categories_that_only_the_sensor_clock_has(tmp_path: Path) -> None:
    """Host time sees every scan stopped; sensor time sees them moving: the moving categories must still appear."""
    samples = []
    for k in range(6):
        path = tmp_path / f"s{k}_radar_kpi.npz"
        _write_dump(path, seed=2 * k, generated="real")  # even seeds: host ego speed 0 (stopped)
        (tmp_path / f"s{k}_radar_kpi.ego.json").write_text(
            json.dumps({"key": f"drive{2 * k}_0_1", "ego_sensor": [8.0] * _T})
        )
        samples.append(sdr.load_sample(path))
    host_only = sdr._score([dict(s, ego=s["ego_host"]) for s in samples], (0, 2))
    sensor_only = sdr._score([dict(s, ego=s["ego_sensor"]) for s in samples], (0, 2), points=False)
    result = sdr.score(samples)
    assert result["ego_time"] == "sensor"
    for cond in ("recon", "copy", "dit"):
        for key in [k for k in sensor_only[cond] if k.startswith("static_fraction")]:
            assert result[cond][key] == sensor_only[cond][key]
            assert result[cond][key + "_host"] == host_only[cond].get(key)
    for key in [k for k in sensor_only["bootstrap"] if k.endswith(("/moving", "/stopped"))]:
        assert result["bootstrap"][key] == sensor_only["bootstrap"][key]


def test_point_f1_is_zero_when_one_side_is_empty_and_undefined_when_both_are() -> None:
    assert sdr._prf(0, 10, 0)["f1"] == 0.0
    assert sdr._prf(10, 0, 0)["f1"] == 0.0
    assert sdr._prf(0, 0, 0)["f1"] is None
    assert sdr._prf(10, 10, 5)["f1"] == pytest.approx(0.5)


def test_scoring_a_run_holds_one_samples_dense_rows_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real dump expands to ~1.4 GiB of dense rows: the run must not keep every sample's rows alive at once."""
    for k in range(6):
        _write_dump(tmp_path / "run" / "Iter000000500" / f"s{k}_radar_kpi.npz", seed=k, generated="real")
    alive, peak = set(), [0]
    original = sdr.dense

    def tracked(npz, row, shape):
        clip = original(npz, row, shape)
        alive.add(id(clip))
        peak[0] = max(peak[0], len(alive))
        weakref.finalize(clip, alive.discard, id(clip))
        return clip

    monkeypatch.setattr(sdr, "dense", tracked)
    out = tmp_path / "out.json"
    argv = ["score_dit_radar", "--runs", f"run={tmp_path / 'run'}", "--out", str(out), "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)  # in-process: the parallel path holds one sample's rows per worker
    sdr.main()
    assert json.loads(out.read_text())["run"]["samples"] == 6
    assert 1 <= peak[0] <= 3  # one sample's real, clean and generated rows


@pytest.mark.serial
@pytest.mark.no_xdist
def test_streamed_scoring_matches_scoring_with_the_rows_in_memory(tmp_path: Path) -> None:
    """Rows loaded per sample give the same JSON as rows held up front, past the 64-sample static-sign calibration
    and through the sensor-time pass."""
    paths = []
    for k in range(66):
        path = tmp_path / f"s{k}_radar_kpi.npz"
        _write_dump(path, seed=k, generated="noise" if k % 3 else "real")
        (tmp_path / f"s{k}_radar_kpi.ego.json").write_text(
            json.dumps({"key": f"drive{k}_0_1", "ego_sensor": [6.0 if k % 4 else 0.0] * _T})
        )
        paths.append(path)
    in_memory = sdr.score([sdr.load_sample(p) for p in paths])
    streamed = sdr.score([sdr.load_sample(p, rows=False) for p in paths])
    parallel = sdr.score([sdr.load_sample(p, rows=False) for p in paths], workers=3)
    assert streamed["ego_time"] == "sensor"
    assert json.dumps(streamed, default=float) == json.dumps(in_memory, default=float)
    assert json.dumps(parallel, default=float) == json.dumps(in_memory, default=float)


def _full(per_clip: list[tuple[list[int], list[int], list[int]]], repeats: int) -> tuple[dict, list[dict]]:
    """Per-window counts ``[n_pred, n_ref, pred_hit, ref_hit]`` (recon, copy, dit) of clips, each drawn ``repeats``
    times (identical draws of one clip), with their strata."""
    full = {c: {"occ_r0": {}, "per_window": []} for c in ("recon", "copy", "dit")}
    strata = []
    for k, rows in enumerate(per_clip):
        for _ in range(repeats):
            for cond, row in zip(("recon", "copy", "dit"), rows, strict=True):
                full[cond]["per_window"].append({"group": f"clip{k}", "r0": row})
            strata.append({"moving": True, "prefix": True, "group": f"clip{k}"})
    return full, strata


def test_bootstrap_resamples_clips_not_repeated_draws() -> None:
    """Regression (Codex, tracked change): repeated draws of the same clip narrowed the CI as if they were new clips."""
    rng = np.random.default_rng(0)
    clips = []
    for _ in range(6):
        dit_hit = int(rng.integers(0, 10))
        clips.append(([10, 10, 9, 9], [10, 10, 3, 3], [10, 10, dit_hit, dit_hit]))
    once, strata_once = _full(clips, 1)
    many, strata_many = _full(clips, 100)
    a = sdr.bootstrap(once, strata_once)["occ_r0/all"]
    b = sdr.bootstrap(many, strata_many)["occ_r0/all"]
    assert a["clusters"] == b["clusters"] == 6 and (a["n"], b["n"]) == (6, 600)
    for stat in ("f1_dit", "f1_dit_minus_copy", "dit_skill"):
        assert b[stat] == pytest.approx(a[stat])  # same point estimate and the same CI: 6 independent clips either way


def test_point_bootstrap_resamples_clips_not_repeated_draws() -> None:
    rows = [{"n_pred": 10, "n_ref": 10, "occ_matched": m, "joint_matched": m, "rb_pred_hit": m, "rb_ref_hit": m}
            for m in (2, 9, 5, 7, 1, 8)]  # fmt: skip
    once = sdr.point_bootstrap(rows, [f"clip{k}" for k in range(6)])
    many = sdr.point_bootstrap(
        [r for r in rows for _ in range(100)], [f"clip{k}" for k in range(6) for _ in range(100)]
    )
    assert many == pytest.approx(once)


def test_an_undefined_doppler_phase_never_matches_and_never_counts_as_static() -> None:
    """Regression (Codex, tracked change): an occupied cell with (sin, cos) = (0, 0) decoded as a valid zero velocity."""
    from cosmos_framework.evaluation.tokenizer.radar.dit_proxy import metrics

    ref = np.zeros((6, 1, _H, _W), np.float32)
    pred = np.zeros_like(ref)
    ref[:, 0, 10, 10] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]  # stationary reference point: phase 0, v = 0
    pred[:, 0, 10, 10] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # occupied, undefined phase
    a, ego = np.array([_A]), np.array([0.0])
    counts = sdr._point_counts(pred, ref, a)
    assert (counts["n_pred"], counts["n_ref"], counts["occ_matched"]) == (1, 1, 1)  # still an occupied point
    assert counts["joint_matched"] == 0
    scorer = metrics.ConditionScorer(radii=(0,))
    scorer.add(pred, ref, a, ego)
    summary = scorer.summary()
    assert summary["doppler_w1_true_a"] is None  # no defined predicted velocity to compare
    assert summary["doppler_phase_undefined_pred"] == 1
    static = summary["static_fraction_stopped"]
    assert static["pred"] == 0.0 and static["pred_points"] == 1 and static["ref"] == 1.0


def test_static_sign_needs_moving_evidence_and_does_not_depend_on_input_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (Codex, tracked change): the sign was calibrated on the first 64 samples only, moving or not."""
    base = _samples(tmp_path, "real", n=2)[0]
    stopped = [dict(base, key=f"stopped{k}") for k in range(64)]
    moving = dict(base, key="moving")

    def counts(sample: dict) -> dict[str, tuple[int, int]]:
        return {"+1": (0, 10), "-1": (10, 10)} if sample["key"] == "moving" else {"+1": (0, 0), "-1": (0, 0)}

    monkeypatch.setattr(sdr, "_static_counts", counts)
    for order in ([*stopped, moving], [moving, *stopped]):
        assert sdr._score(order, points=False)["static_sign"]["sign"] == -1.0
    only_stopped = sdr._score(stopped[:6], points=False)
    assert only_stopped["static_sign"]["sign"] is None
    assert only_stopped["static_consistency"].startswith("unavailable")
    assert not any(k.startswith("static_fraction") for k in only_stopped["dit"])


@pytest.mark.L0
@pytest.mark.CPU
def test_dumps_whose_phases_are_all_undefined_are_not_static_sign_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (Greptile, tracked change): occupied moving points with undefined phases filled the calibration budget."""
    from cosmos_framework.evaluation.tokenizer.radar.dit_proxy import metrics

    ego, a = np.array([5.0]), np.array([_A])

    def clip(defined: bool) -> np.ndarray:
        c = np.zeros((6, 1, _H, _W), np.float32)
        cols = np.arange(_W)
        velocity = -ego[0] * metrics.azimuth_cos(_W)  # the static world under sign -1
        angle = np.pi * velocity * 2.0 / a[0]
        c[metrics.MASK, 0, 10, cols] = 1.0
        if defined:
            c[metrics.SIN_PHASE, 0, 10, cols], c[metrics.COS_PHASE, 0, 10, cols] = np.sin(angle), np.cos(angle)
        return c

    clips = {"undefined": clip(False), "defined": clip(True)}

    def counts(sample: dict) -> dict[str, tuple[int, int]]:
        c = clips[sample["kind"]]
        return metrics.static_inliers(metrics.radial_velocity(c, a), metrics.occupancy(c), a, ego)

    monkeypatch.setattr(sdr, "_static_counts", counts)
    assert counts({"kind": "undefined"}) == {"+1": (0, 0), "-1": (0, 0)}  # no defined velocity: no evidence
    samples = [{"kind": "undefined"}] * 64 + [{"kind": "defined"}]
    sign, _, used = sdr.static_sign_calibration(samples)
    assert (sign, used) == (-1.0, 1)  # the undefined dumps no longer use up the 64-dump budget
    assert sdr.static_sign_calibration([{"kind": "undefined"}] * 3)[0] is None  # unavailable, not a guessed +1


@pytest.mark.L0
@pytest.mark.CPU
def test_the_static_consistency_note_follows_the_clock_the_static_kpis_come_from(tmp_path: Path) -> None:
    """Regression (review, tracked change): the host pass's "unavailable" note was kept next to valid sensor-time fractions."""
    samples = []
    for k in range(6):
        path = tmp_path / f"s{k}_radar_kpi.npz"
        _write_dump(path, seed=2 * k, generated="real")  # even seeds: host ego speed 0, so no host sign
        (tmp_path / f"s{k}_radar_kpi.ego.json").write_text(
            json.dumps({"key": f"drive{2 * k}_0_1", "ego_sensor": [8.0] * _T})
        )
        samples.append(sdr.load_sample(path))
    host_only = sdr._score([dict(s, ego=s["ego_host"]) for s in samples], (0, 2))
    assert host_only["static_sign"]["sign"] is None and host_only["static_consistency"].startswith("unavailable")
    result = sdr.score(samples)
    assert result["static_sign"]["sign"] is not None and result["dit"]["static_fraction_moving"]["ref"] is not None
    assert "static_consistency" not in result  # the sensor clock calibrated a sign: its fractions are valid
    assert result["static_consistency_host"] == host_only["static_consistency"]


@pytest.mark.L0
@pytest.mark.CPU
def test_stopped_static_fractions_depend_on_the_sign_so_they_are_dropped_without_one() -> None:
    """ "Stopped" is ego speed below STOPPED_MPS, not zero: the expected static Doppler still carries the sign."""
    from cosmos_framework.evaluation.tokenizer.radar.dit_proxy import metrics

    ego, a = np.array([0.4]), np.array([_A])  # stopped (< 0.5 m/s) but not standing still
    clip = np.zeros((6, 1, _H, _W), np.float32)
    velocity = -ego[0] * metrics.azimuth_cos(_W)  # the static world under sign -1
    angle = np.pi * velocity * 2.0 / a[0]
    clip[metrics.MASK, 0, 10, :] = 1.0
    clip[metrics.SIN_PHASE, 0, 10, :], clip[metrics.COS_PHASE, 0, 10, :] = np.sin(angle), np.cos(angle)
    fractions = {}
    for sign in (1.0, -1.0):
        scorer = metrics.ConditionScorer(radii=(0,), sign=sign)
        scorer.add(clip, clip, a, ego)
        fractions[sign] = scorer.summary()["static_fraction_stopped"]["ref"]
    assert fractions[-1.0] == 1.0 and fractions[1.0] < 1.0


@pytest.mark.L0
@pytest.mark.CPU
def test_point_bootstrap_needs_the_same_minimum_clip_count_as_the_occupancy_bootstrap() -> None:
    """Regression (review, tracked change): one clip's repeated draws gave a zero-width point-cloud CI."""
    row = {"n_pred": 10, "n_ref": 10, "occ_matched": 7, "joint_matched": 5, "rb_pred_hit": 6, "rb_ref_hit": 6}
    for clips in (1, 3):
        groups = [f"clip{k % clips}" for k in range(12)]  # 12 draws of `clips` clips
        assert sdr.point_bootstrap([dict(row) for _ in groups], groups) is None
    groups = [f"clip{k}" for k in range(sdr.MIN_BOOTSTRAP_CLIPS)]
    rows = [dict(row, occ_matched=m, joint_matched=m) for m in range(2, 2 + len(groups))]
    ci = sdr.point_bootstrap(rows, groups)
    assert ci is not None and ci["joint_f1"][0] < ci["joint_f1"][1]


@pytest.mark.L0
@pytest.mark.CPU
def test_scored_point_summaries_report_their_clip_count(tmp_path: Path) -> None:
    few = sdr.score(_samples(tmp_path / "few", "real", n=3))
    assert few["dit"]["points"]["clusters"] == 3 and few["dit"]["points"]["ci95"] is None
    enough = sdr.score(_samples(tmp_path / "enough", "real", n=6))
    assert enough["dit"]["points"]["clusters"] == 6 and enough["dit"]["points"]["ci95"] is not None


@pytest.mark.serial
@pytest.mark.no_xdist
def test_parallel_scoring_gives_the_same_json_as_scoring_in_one_process(tmp_path: Path) -> None:
    """``workers > 1`` (process pool, per-sample parts merged in order) is identical to ``workers=1``: through the
    static-sign calibration, a skipped short window, the seeded velocity subsampling (300 points x 12 scans per window
    exceeds the cap) and the sensor-time pass."""
    paths = []
    for k in range(9):
        path = tmp_path / f"s{k}_radar_kpi.npz"
        _write_dump(path, seed=k, generated="noise" if k % 3 else "real", per_scan=300, prefix=5 if k == 4 else 3)
        (tmp_path / f"s{k}_radar_kpi.ego.json").write_text(
            json.dumps({"key": f"drive{k}_0_1", "ego_sensor": [6.0 if k % 4 else 0.0] * _T})
        )
        paths.append(path)
    samples = [sdr.load_sample(p, rows=False) for p in paths]
    serial = sdr.score(samples, workers=1)
    parallel = sdr.score(samples, workers=3)
    assert serial["ego_time"] == "sensor" and serial["dit"]["windows"] == 8  # the prefix-5 window is too short
    assert json.dumps(parallel, default=float) == json.dumps(serial, default=float)


@pytest.mark.serial
@pytest.mark.no_xdist
def test_parallel_calibration_stops_where_the_serial_one_does(tmp_path: Path) -> None:
    """The static-sign calibration stops after 64 clips with moving evidence. A sample beyond that point that cannot be
    read (here: a short window whose dump is gone) is never touched serially, and in parallel it is never submitted
    (at most as many samples are in flight as could still be needed), so both paths succeed with the same JSON."""
    paths = []
    for k in range(65):
        path = tmp_path / f"s{k}_radar_kpi.npz"
        _write_dump(path, seed=2 * k + 1, generated="real", prefix=5 if k == 64 else 3)  # odd seed: moving ego
        paths.append(path)
    samples = [sdr.load_sample(p, rows=False) for p in paths]
    paths[-1].unlink()
    serial = sdr.score(samples, workers=1)
    parallel = sdr.score(samples, workers=3)
    assert serial["static_sign"]["clips"] == 64
    assert json.dumps(parallel, default=float) == json.dumps(serial, default=float)


_static_counts_of_test = sdr._static_counts


def _die(_args: object) -> None:
    os._exit(1)  # a worker killed without a Python exception (OOM kill, signal)


@pytest.mark.serial
@pytest.mark.no_xdist
def test_a_worker_that_dies_fails_the_run_instead_of_hanging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    samples = _samples(tmp_path, "real", n=3)
    monkeypatch.setattr(sdr, "_window_part", _die)
    with pytest.raises(BrokenProcessPool):
        sdr.score(samples, workers=2)


def _dies_beyond_the_calibration(sample: dict) -> dict:
    if sample["key"] == "drive129_0_1":
        os._exit(1)
    return _static_counts_of_test(sample)


@pytest.mark.serial
@pytest.mark.no_xdist
def test_parallel_calibration_never_reads_a_sample_the_serial_one_would_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calibration keeps no more samples in flight than could still be needed: a sample past the 64th with moving
    evidence is never submitted, so even one that would kill its worker does not fail the run."""
    paths = []
    for k in range(65):
        path = tmp_path / f"s{k}_radar_kpi.npz"
        _write_dump(path, seed=2 * k + 1, generated="real")  # odd seed: moving ego, so every clip is evidence
        paths.append(path)
    samples = [sdr.load_sample(p, rows=False) for p in paths]
    monkeypatch.setattr(sdr, "_static_counts", _dies_beyond_the_calibration)
    serial = sdr.static_sign_calibration(samples, pool=None)
    with ProcessPoolExecutor(3) as pool:
        assert sdr.static_sign_calibration(samples, pool=pool, ahead=6) == serial
    assert serial[2] == 64


_LANCE_URL = (
    "lance+s3://db/samples.lance?version=38212&sample_id=sid0&column=radar_tokenizer_ars620_sensortime_v1_assets"
    "&data_uri=gs%3A%2F%2Fdb%2Fshard.tar&byte_offset=512&byte_length=1024"
)


@pytest.mark.parametrize(
    ("meta_url", "dump_url", "accepted"),
    [
        ("shard_a.tar", "shard_a.tar", True),  # WebDataset dumps: exact url
        ("shard_a.tar", "shard_b.tar", False),
        (_LANCE_URL, _LANCE_URL, True),
        (_LANCE_URL.replace("version=38212", "version=38300"), _LANCE_URL, True),  # same row, later table version
        (_LANCE_URL.replace("sample_id=sid0", "sample_id="), _LANCE_URL, True),  # same radar asset
        (
            _LANCE_URL.replace("sample_id=sid0", "sample_id=sid9").replace("byte_offset=512", "byte_offset=0"),
            _LANCE_URL,
            False,
        ),
        ("shard_a.tar", _LANCE_URL, False),  # a WebDataset dump's file never identifies a Lance dump
        # same row, other radar column (host time vs sensor time) and another asset: a different physical scan
        (
            _LANCE_URL.replace("sensortime_v1", "v1").replace("byte_offset=512", "byte_offset=0"),
            _LANCE_URL,
            False,
        ),
        # same row id in another table, other asset
        (
            _LANCE_URL.replace("db/samples", "db2/samples").replace("byte_offset=512", "byte_offset=0"),
            _LANCE_URL,
            False,
        ),
        # other column but the very same radar bytes: accepted through the asset
        (_LANCE_URL.replace("sensortime_v1", "v1"), _LANCE_URL, True),
        # same row, later table version that points the row at other radar bytes: refused
        (
            _LANCE_URL.replace("version=38212", "version=38300").replace("byte_offset=512", "byte_offset=0"),
            _LANCE_URL,
            False,
        ),
        (_LANCE_URL.replace("byte_length=1024", "byte_length=2048"), _LANCE_URL, False),
    ],
)
def test_the_file_identity_accepts_lance_urls_by_row_or_asset(meta_url: str, dump_url: str, accepted: bool) -> None:
    assert (sdr.url_identity_error(meta_url, dump_url) is None) is accepted


def test_a_host_time_fallback_is_counted_and_logged(tmp_path: Path, capsys) -> None:
    samples = _samples(tmp_path, "real")
    out = sdr.score(samples)
    assert out["ego_time"] == "host" and out["ego_host_fallback_samples"] == len(samples)
    assert "HOST-TIME FALLBACK" in capsys.readouterr().err


def test_a_host_time_fallback_fails_when_sensor_time_is_required(tmp_path: Path) -> None:
    samples = _samples(tmp_path, "real")
    with pytest.raises(sdr.SensorEgoMissing):
        sdr.score(samples, require_sensor_ego=True)
    for s in samples:
        s["ego_sensor"] = np.full(_T, 5.0)
    out = sdr.score(samples, require_sensor_ego=True)
    assert out["ego_time"] == "sensor"  # every sample has sensor time: no fallback, no error
    assert out["ego_require_sensor"] is True  # the setting is recorded in the result
    samples[0]["ego_fallback"] = 3  # three scans of one sample filled from host time
    with pytest.raises(sdr.SensorEgoMissing, match="3 scans"):
        sdr.score(samples, require_sensor_ego=True)
    out = sdr.score(samples)
    assert out["ego_sensor_host_fallback_scans"] == 3  # not required: counted, not refused
    assert "ego_require_sensor" not in out


def test_a_file_without_any_sensor_value_leaves_the_window_at_host_time(tmp_path: Path) -> None:
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    (tmp_path / "s_radar_kpi.ego.json").write_text(json.dumps({"key": "drive1_0_1", "ego_sensor": [None] * _T}))
    sample = sdr.load_sample(path)
    assert sample["ego_sensor"] is None and sample["ego_fallback"] == 0


def _doubled_frame_dump(tmp_path: Path, dump_speeds: list[float], file_speeds: list[float | None]) -> Path:
    """A dump whose scans 4 and 5 share camera frame 4, and a matching sensor-time file with ``file_speeds``."""
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    frames = [0, 1, 2, 3, 4, 4, *range(6, _T)]
    data = dict(np.load(path))
    data["url"] = np.array("shard_a.tar")
    data["radar_frame_indices"] = np.array(frames, dtype=np.float32)
    data["radar_ego_speed"] = np.array(dump_speeds, dtype=np.float32)
    np.savez_compressed(path, **data)
    meta = {"key": "drive1_0_1", "url": "shard_a.tar", "source": "sensor", "radar_frame_indices": frames,
            "ego_sensor": file_speeds, "cycle_mapping": sdr.CYCLE_MAPPING}  # fmt: skip
    (tmp_path / "s_radar_kpi.ego.json").write_text(json.dumps(meta))
    return path


@pytest.mark.parametrize("rule", ["per_cycle", "frame_last"])
def test_a_doubled_frame_dump_from_either_producer_is_accepted(tmp_path: Path, rule: str) -> None:
    """Today's producer writes each cycle's own speed on a doubled frame; dumps made before 2026-11-09 wrote the frame's
    last cycle's speed for both scans. The file keeps each cycle's own, and both kinds of dump are its dump."""
    own = [float(i) for i in range(_T)]
    dump = own if rule == "per_cycle" else [*own[:4], own[5], *own[5:]]
    sample = sdr.load_sample(_doubled_frame_dump(tmp_path, dump, own))
    assert not sample["ego_sidecar_rejected"]
    np.testing.assert_allclose(sample["ego_sensor"], own)  # scored with each cycle's own speed either way


def test_a_doubled_frame_dump_following_neither_producer_is_refused(tmp_path: Path, capsys) -> None:
    own = [float(i) for i in range(_T)]
    sample = sdr.load_sample(_doubled_frame_dump(tmp_path, [*own[:5], own[4], *own[6:]], own))
    assert sample["ego_sidecar_rejected"] and "1 ego_sensor speeds differ" in capsys.readouterr().err


def test_a_null_last_cycle_on_a_doubled_frame_is_unmapped_not_a_crash(tmp_path: Path) -> None:
    """The frame's last cycle has no sensor-time speed (e.g. outside the sensor-time pose window): under the old
    producer's rule the first scan on that frame then has no speed to compare, so it is left out, never float(None)."""
    own = [float(i) for i in range(_T)]
    file_speeds: list[float | None] = [*own[:5], None, *own[6:]]
    sample = sdr.load_sample(_doubled_frame_dump(tmp_path, own, file_speeds))
    assert not sample["ego_sidecar_rejected"] and sample["ego_fallback"] == 1
    np.testing.assert_allclose(sample["ego_sensor"], own)  # the null scan falls back to the dump's host speed
    meta = json.loads((tmp_path / "s_radar_kpi.ego.json").read_text())
    assert sdr.sidecar_speed_error(meta, np.load(tmp_path / "s_radar_kpi.npz")) is None


@pytest.mark.parametrize(
    "broken",
    [
        "{not json",
        json.dumps(
            {
                "key": "drive1_0_1",
                "url": "shard_a.tar",
                "source": "sensor",
                "radar_frame_indices": [None] * _T,
                "ego_sensor": [7.0] * _T,
            }
        ),  # fmt: skip
        json.dumps({"key": "drive1_0_1", "url": "shard_a.tar", "source": "sensor", "ego_sensor": ["fast"] * _T}),
        # a host-time file whose host speeds check out but whose sensor-time speeds are not numbers
        json.dumps(
            {
                "key": "drive1_0_1",
                "url": "shard_a.tar",
                "source": "host",
                "ego_host": [5.0] * _T,
                "ego_sensor": ["fast"] * _T,
            }
        ),  # fmt: skip
    ],
)
def test_a_malformed_ego_file_is_refused_and_the_run_goes_on(tmp_path: Path, broken: str, capsys) -> None:
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    data = dict(np.load(path))
    data["url"] = np.array("shard_a.tar")
    data["radar_frame_indices"] = np.arange(_T, dtype=np.float32)
    np.savez_compressed(path, **data)
    (tmp_path / "s_radar_kpi.ego.json").write_text(broken)
    sample = sdr.load_sample(path)
    assert sample["ego_sidecar_rejected"] and sample["ego_sensor"] is None
    assert "unreadable" in capsys.readouterr().err


def test_a_sensor_time_dump_takes_its_host_speeds_from_the_sidecar(tmp_path: Path) -> None:
    """A dump that reads the sensor-time radar has sensor-time speeds; its host-time diagnostics and the fallback of a
    scan without a sensor-time speed must use the sidecar's host speeds, not the dump's."""
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    data = dict(np.load(path))
    data["url"] = np.array("shard_a.tar")
    data["radar_frame_indices"] = np.arange(_T, dtype=np.float32)
    data["radar_ego_speed"] = np.full(_T, 7.0, dtype=np.float32)  # sensor-time speeds
    np.savez_compressed(path, **data)
    host = [None] + [6.0] * (_T - 1)  # the host clock's speeds differ; one scan has none
    sensor = [7.0] * (_T - 2) + [None, 7.0]  # one scan without a sensor-time speed
    meta = {"key": "drive1_0_1", "url": "shard_a.tar", "source": "sensor", "radar_frame_indices": list(range(_T)),
            "host_timestamp_us": list(range(_T)), "ego_sensor": sensor, "ego_host": host}  # fmt: skip
    (tmp_path / "s_radar_kpi.ego.json").write_text(json.dumps(meta))
    sample = sdr.load_sample(path)
    assert not sample["ego_sidecar_rejected"] and sample["ego_fallback"] == 1
    np.testing.assert_allclose(sample["ego_host"], [7.0] + [6.0] * (_T - 1))  # no host speed: the dump's
    np.testing.assert_allclose(sample["ego_sensor"], [7.0] * (_T - 2) + [6.0, 7.0])  # falls back to the host speed
    host_dump = tmp_path / "h" / "s_radar_kpi.npz"  # a host-time dump: its own speeds are the host speeds
    _write_dump(host_dump, seed=1, generated="real")
    assert np.array_equal(sdr.load_sample(host_dump)["ego_host"], sdr.load_sample(host_dump)["ego"])


def test_non_finite_ego_speeds_are_no_speeds(tmp_path: Path) -> None:
    """A NaN speed neither matches the dump nor counts as an available sensor-time speed: an all-NaN file is refused
    (so sensor time, when required, is refused), and a single NaN scan falls back to the host speed."""
    path = tmp_path / "s_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    data = dict(np.load(path))
    data["url"] = np.array("shard_a.tar")
    data["radar_frame_indices"] = np.arange(_T, dtype=np.float32)
    data["radar_ego_speed"] = np.full(_T, 7.0, dtype=np.float32)  # sensor-time speeds
    np.savez_compressed(path, **data)
    meta = {"key": "drive1_0_1", "url": "shard_a.tar", "source": "sensor", "radar_frame_indices": list(range(_T)),
            "host_timestamp_us": list(range(_T)), "ego_host": [6.0] * _T}  # fmt: skip
    side = tmp_path / "s_radar_kpi.ego.json"
    side.write_text(json.dumps({**meta, "ego_sensor": [float("nan")] * _T}))  # json writes NaN
    sample = sdr.load_sample(path)
    assert sample["ego_sidecar_rejected"] and sample["ego_sensor"] is None
    with pytest.raises(sdr.SensorEgoMissing):
        sdr.score([sample], require_sensor_ego=True)
    assert sdr.dump_speed_rules({"per_cycle": [float("nan"), 7.0]}, [7.0, float("nan")]) == ([], 0, 0)
    side.write_text(json.dumps({**meta, "ego_sensor": [7.0] * (_T - 1) + [float("inf")]}))
    sample = sdr.load_sample(path)
    assert not sample["ego_sidecar_rejected"] and sample["ego_fallback"] == 1
    np.testing.assert_allclose(sample["ego_sensor"], [7.0] * (_T - 1) + [6.0])  # the host speed, not infinity

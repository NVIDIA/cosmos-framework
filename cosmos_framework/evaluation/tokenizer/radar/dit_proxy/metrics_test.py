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

from __future__ import annotations

import numpy as np
import pytest

from cosmos_framework.data.tokenizer.radar.grid import COS_PHASE, MASK, SIN_PHASE
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.metrics import (
    ConditionScorer,
    ambiguity_cycle_metrics,
    azimuth_cos,
    dit_skill,
    f1_from_counts,
    paired_skill_bootstrap,
    radial_velocity,
    static_residual,
    static_sign,
    tolerant_counts,
    wasserstein_1d,
)


def _clip(
    points: list[tuple[int, int, int]], velocity: float | np.ndarray, ambiguity: np.ndarray, shape=(3, 32, 40)
) -> np.ndarray:
    """Native clip with occupied cells at (scan, row, col) carrying the given radial velocity."""
    t, h, w = shape
    clip = np.zeros((6, t, h, w), np.float32)
    clip[COS_PHASE] = 1.0
    for i, (scan, row, col) in enumerate(points):
        v = velocity[i] if isinstance(velocity, np.ndarray) else velocity
        theta = 2 * np.pi * v / ambiguity[scan]
        clip[MASK, scan, row, col] = 1.0
        clip[SIN_PHASE, scan, row, col] = np.sin(theta)
        clip[COS_PHASE, scan, row, col] = np.cos(theta)
    return clip


@pytest.mark.L0
@pytest.mark.CPU
def test_tolerant_f1() -> None:
    ref = np.zeros((1, 10, 10), bool)
    ref[0, 5, 5] = True
    ref[0, 1, 1] = True
    pred = np.zeros_like(ref)
    pred[0, 5, 7] = True  # 2 cells off one reference point
    exact = tolerant_counts(pred, ref, 0)
    tol = tolerant_counts(pred, ref, 2)
    assert f1_from_counts(*(float(exact[k][0]) for k in ("n_pred", "n_ref", "pred_hit", "ref_hit")))["f1"] == 0.0
    scores = f1_from_counts(*(float(tol[k][0]) for k in ("n_pred", "n_ref", "pred_hit", "ref_hit")))
    assert scores["precision"] == 1.0 and scores["recall"] == 0.5 and abs(scores["f1"] - 2 / 3) < 1e-12
    assert f1_from_counts(0, 0, 0, 0)["f1"] is None


@pytest.mark.L0
@pytest.mark.CPU
def test_velocity_static_world_and_sign_calibration() -> None:
    a = np.array([21.5, 19.0, 24.5])
    ego = np.array([30.0, 30.0, 0.0])
    cols = 40
    points = [(s, 10, c) for s in range(3) for c in range(0, cols, 4)]
    cosine = azimuth_cos(cols)
    # static points of a sensor whose convention is v = -v_ego cos(az), wrapped into [-A/2, A/2)
    raw = np.array([-ego[s] * cosine[c] for s, _, c in points])
    wrapped = np.array([(v + a[s] / 2) % a[s] - a[s] / 2 for v, (s, _, _) in zip(raw, points)])
    clip = _clip(points, wrapped, a)
    v = radial_velocity(clip, a)
    occ = clip[MASK] >= 0.5
    assert np.allclose(v[occ], wrapped, atol=1e-5)
    sign, fractions = static_sign([v], [occ], [a], [ego])
    assert sign == -1.0 and fractions["-1"] == 1.0 and fractions["+1"] < 0.5
    assert np.abs(static_residual(v, a, ego, -1.0)[occ]).max() < 1e-4


@pytest.mark.L0
@pytest.mark.CPU
def test_wasserstein_and_skill() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    assert wasserstein_1d(x, x) == 0.0
    assert abs(wasserstein_1d(x, x + 0.5) - 0.5) < 1e-9
    assert wasserstein_1d(x, np.zeros(0)) is None
    assert dit_skill(0.6, 0.5, 0.9) == pytest.approx(0.25)
    assert dit_skill(0.5, 0.5, 0.5) is None


@pytest.mark.L0
@pytest.mark.CPU
def test_ambiguity_cycle_metrics() -> None:
    window = np.array([21.4, 19.0, 24.6, 21.6, 18.9, 24.4, 21.5, 19.1, 24.5, 21.3, 19.2, 24.3])
    good = ambiguity_cycle_metrics(window[4:] + 0.1, window, first_index=4)
    assert good["band_hit"].all() and good["valid_cycle"].all() and np.allclose(good["abs_error"], 0.1)
    stuck = ambiguity_cycle_metrics(np.full(8, 21.5), window, first_index=4)
    assert stuck["band_hit"].mean() == pytest.approx(2 / 8) and not stuck["valid_cycle"].any()
    assert ambiguity_cycle_metrics(np.full(8, 21.5), np.linspace(18, 26, 12), first_index=4) is None


@pytest.mark.L0
@pytest.mark.CPU
def test_condition_scorer_identity_and_overgeneration() -> None:
    a = np.array([21.5, 19.0, 24.5])
    ego = np.array([5.0, 5.0, 0.2])
    points = [(s, r, c) for s in range(3) for r in (3, 9, 20) for c in (5, 17, 30)]
    ref = _clip(points, 1.25, a)
    scorer = ConditionScorer(radii=(0, 2), sign=-1.0)
    scorer.add(ref, ref, a, ego, a_hat=a.copy(), window_ambiguity=np.tile(a, 3), first_index=3)
    out = scorer.summary()
    assert out["occ_r0"]["f1"] == 1.0 and out["occ_r2"]["f1_per_step"] == [1.0, 1.0, 1.0]
    assert out["point_ratio_median"] == 1.0 and out["doppler_w1_true_a"] == pytest.approx(0.0, abs=1e-6)
    assert out["a_band_accuracy"] == 1.0 and out["a_hat_mae_mps"] == pytest.approx(0.0, abs=1e-9)
    assert out["static_fraction_stopped"]["pred_points"] == 9 and out["static_fraction_moving"]["ref_points"] == 18
    dense = _clip(points + [(s, 25, c) for s in range(3) for c in range(0, 40, 2)], 1.25, a)
    over = ConditionScorer(radii=(0,), sign=-1.0)
    over.add(dense, ref, a, ego)
    summary = over.summary()
    assert summary["point_ratio_median"] == pytest.approx(29 / 9) and summary["occ_r0"]["recall"] == 1.0
    assert "a_band_accuracy" not in summary


@pytest.mark.L0
@pytest.mark.CPU
def test_nonfinite_a_hat_is_a_miss() -> None:
    window = np.array([21.4, 19.0, 24.6, 21.6, 18.9, 24.4, 21.5, 19.1, 24.5, 21.3, 19.2, 24.3])
    a_hat = window[4:].copy()
    a_hat[2] = np.nan  # a generated scan with no occupied cell
    out = ambiguity_cycle_metrics(a_hat, window, first_index=4)
    assert out["band_hit"].sum() == 7 and not out["finite"][2]
    assert out["valid_cycle"].tolist() == [False, False, False, True, True, True]
    assert np.isnan(out["abs_error"][2]) and np.nanmax(out["abs_error"]) == pytest.approx(0.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_skill_bootstrap() -> None:
    def windows(rows: list[list[int]]) -> list[dict]:
        return [{"group": f"d{i // 2}", "r2": r} for i, r in enumerate(rows)]

    recon = windows([[10, 10, 10, 10]] * 8)
    copy = windows([[10, 10, 5, 5]] * 8)  # F1 0.5
    good = windows([[10, 10, 8, 8]] * 8)  # F1 0.8 -> skill 0.6
    bad = windows([[10, 10, 6, 6]] * 8)  # F1 0.6 -> skill 0.2
    out = paired_skill_bootstrap(
        {"recon": recon, "copy": copy, "dit": bad}, {"recon": recon, "copy": copy, "dit": good}, 2, reps=50
    )
    assert out["groups"] == 4
    assert out["delta_skill"] == pytest.approx(-0.4) and out["delta_skill_ci95"] == pytest.approx([-0.4, -0.4])
    assert out["delta_raw_f1_gain"] == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        paired_skill_bootstrap(
            {"recon": recon[:6], "copy": copy[:6], "dit": bad[:6]}, {"recon": recon, "copy": copy, "dit": good}, 2
        )


def _random_window(rng: np.random.Generator, k: int = 4, h: int = 48, w: int = 48, fill: float = 0.6) -> np.ndarray:
    """``[6,k,h,w]`` clip with ``fill`` of the cells occupied at random phases (enough points to trip the velocity cap)."""
    clip = np.zeros((6, k, h, w), np.float32)
    occ = rng.random((k, h, w)) < fill
    theta = rng.uniform(-np.pi, np.pi, (k, h, w))
    clip[MASK] = occ
    clip[SIN_PHASE] = np.where(occ, np.sin(theta), 0.0)
    clip[COS_PHASE] = np.where(occ, np.cos(theta), 0.0)
    return clip


@pytest.mark.L0
@pytest.mark.CPU
def test_merged_deferred_parts_equal_one_scorer_that_saw_every_window() -> None:
    """Scoring windows in separate ``defer_sampling`` parts and merging them in order gives the same summary as one
    scorer, including the seeded velocity subsampling (each window has more points than the per-window cap)."""
    rng = np.random.default_rng(3)
    cycle = np.array([21.5, 19.0, 24.5])
    a = np.tile(cycle, 3)[4:8]  # scans 4..7 of a cleanly 3-cyclic window, so the cycle metrics are kept
    windows = []
    for i in range(5):
        pred, ref = _random_window(rng), _random_window(rng)
        ego = np.array([5.0, 0.2, 6.0, 0.0]) if i % 2 else np.zeros(4)
        a_hat = a + rng.normal(0, 0.5, 4) if i != 2 else None
        windows.append((pred, ref, ego, a_hat))
    assert int(windows[0][0][MASK].sum()) > 200_000 // 64  # the cap is exceeded, so the RNG is used
    whole = ConditionScorer(radii=(0, 2), sign=-1.0, seed=7)
    merged = ConditionScorer(radii=(0, 2), sign=-1.0, seed=7)
    for pred, ref, ego, a_hat in windows:
        kw = {"a_hat": a_hat, "window_ambiguity": np.tile(cycle, 3), "first_index": 4, "group": "g"}
        whole.add(pred, ref, a, ego, **kw)
        part = ConditionScorer(radii=(0, 2), sign=-1.0, defer_sampling=True)
        part.add(pred, ref, a, ego, **kw)
        merged.merge(part)
    summary = whole.summary()
    assert "a_band_accuracy" in summary and summary["a_cycle_windows_skipped"] == 0
    assert repr(merged.summary()) == repr(summary)
    with pytest.raises(ValueError, match="defer_sampling"):
        merged.merge(ConditionScorer(radii=(0, 2), sign=-1.0))
    with pytest.raises(ValueError, match="same radii and sign"):
        merged.merge(ConditionScorer(radii=(0, 2), sign=1.0, defer_sampling=True))

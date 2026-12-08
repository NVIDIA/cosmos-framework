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

import json
import os
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.tools.tokenizer.radar import dit_sensor_kpis as dsk
from cosmos_framework.tools.tokenizer.radar import pooled_dit_criteria as pdc
from cosmos_framework.tools.tokenizer.radar.score_dit_radar_test import _write_dump

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _scan(tmp_path: Path, generated: str, seed: int = 1) -> dict:
    path = tmp_path / generated / "Iter000000500" / f"s{seed}_radar_kpi.npz"
    _write_dump(path, seed=seed, generated=generated)
    out = dsk.sample_scans(path)
    assert out is not None
    return out


def test_a_perfect_dit_matches_every_point_and_the_window_is_twelve_scans(tmp_path: Path) -> None:
    out = _scan(tmp_path, "real")
    assert (out["P"], out["prefix"], out["iteration"]) == (3, 3, 500)
    totals = dsk.sample_totals(out)
    for cond in ("dit", "recon"):
        assert len(out[cond]) == dsk.K == 12
        summary = dsk.sn.summarize(totals[cond])
        assert summary["n_gt"] == summary["n_pred"] == 30 * 12
        for key in ("sn_f1", "sn_k3_f1", "strict_f1", "rb_loose_f1"):
            assert summary[key] == pytest.approx(1.0), (cond, key)
        assert all(row["o_pred_hit"] == row["o_pred"] for row in out[cond])
    assert dsk.sn.summarize(totals["copy"])["strict_f1"] < 0.5  # the repeated last real scan is another scan


def test_an_unrelated_dit_scores_low_and_is_cached(tmp_path: Path) -> None:
    path = tmp_path / "noise" / "Iter000000500" / "s2_radar_kpi.npz"
    _write_dump(path, seed=2, generated="noise")
    cache = tmp_path / "cache"
    dsk._cache_one((str(path), str(cache / "arm" / "Iter000000500" / "s2_radar_kpi.json")))
    (sample,) = dsk.cached_samples(cache, "arm")
    assert dsk.sn.summarize(dsk.sample_totals(sample)["dit"])["strict_f1"] < 0.1
    assert dsk.cached_samples(cache, "arm", 600, 700) == []


def test_counts_rescores_a_dump_resampled_in_place(tmp_path: Path) -> None:
    """Regression: an existing cache entry was kept after its dump was re-sampled in place under the same name."""
    dumps, cache = tmp_path / "dumps", tmp_path / "cache"
    path = dumps / "Iter000000500" / "s0_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    (job,) = dsk.pending_jobs("arm", dumps, cache, 0, 10**9)
    dsk._cache_one(job)
    assert dsk.pending_jobs("arm", dumps, cache, 0, 10**9) == []
    assert dsk.pending_jobs("arm", dumps, cache, 600, 700) == []
    _write_dump(path, seed=2, generated="real")  # another clip, same file name
    os.utime(path, ns=(0, 10**9))  # a distinct mtime even on a coarse-clock file system
    (job,) = dsk.pending_jobs("arm", dumps, cache, 0, 10**9)
    dsk._cache_one(job)
    (sample,) = dsk.cached_samples(cache, "arm")
    assert sample["key"] == "drive2_0_1"
    # An entry with no source record (an older cache) is re-scored as well.
    Path(job[1]).with_suffix(".src").unlink()
    assert dsk.pending_jobs("arm", dumps, cache, 0, 10**9) == [job]


def test_arm_summary_reports_per_horizon_f1_with_bootstrap_cis(tmp_path: Path) -> None:
    samples = [_scan(tmp_path, "real", seed) for seed in range(4)]
    out = dsk.summarize_arm(samples, reps=20)
    assert out["n_samples"] == 4 and out["n_drives"] == 4
    strict = out["dit"]["strict"]
    assert strict["per_h"] == [1.0] * 12 and strict["pooled"] == 1.0
    assert all(lo <= 1.0 <= hi for lo, hi in strict["per_h_ci95"])
    assert out["dit_minus_copy"]["strict"]["first_h_dit_above_copy"] == 1


def _draw(key: str, tp: int, n: int = 100) -> dict:
    return {
        "key": key,
        "drive": key.split("_")[0],
        "iter": 8000,
        "n_pred": n,
        "n_gt": n,
        "sn_k3_noel_tp": tp,
        "sn_k3_tp": tp,
        "strict_tp": tp,
        "ceiling_tp": 60,  # real-vs-real ceiling F1 0.6 at n = 100
        "ceiling_n_pred": n,
        "ceiling_n_gt": n,
    }


def _dop(mean: float | None, missing: list[str] | None = None) -> dict:
    return {"mean": mean, "windows": ["w8k", "w9k", "w10k"], "missing": missing or []}


OK = _dop(1.0)


def test_pooled_rule_passes_a_clearly_better_arm_and_fails_an_equal_one() -> None:
    control = [_draw(f"d{i}_0_1", 30) for i in range(20)]
    better = [_draw(f"d{i}_0_1", 60) for i in range(20)]
    out = pdc.evaluate(better, control, OK, OK)
    assert out["mode"] == "paired by clip" and out["shared_clips"] == 20
    assert out["sn_k3"]["diff"] == pytest.approx(0.3) and out["sn_k3"]["ok"] and out["strict"]["ok"]
    assert out["point_ratio"]["ok"] is False  # both ratios are exactly 1: not closer
    assert out["verdict"] == "FAIL"
    closer = [{**r, "n_pred": 100, "n_gt": 100} for r in better]
    wide = [{**r, "n_pred": 150} for r in control]
    assert pdc.evaluate(closer, wide, OK, OK)["verdict"] == "PASS"
    assert pdc.evaluate(closer, wide, _dop(1.06), OK)["doppler"]["ok"] is False  # Doppler W1 worse than 1.05 x control
    assert pdc.evaluate(control, control, OK, OK)["sn_k3"]["ok"] is False
    assert pdc.evaluate([], control, OK, OK)["verdict"] == "NO DATA"


def test_pooled_rule_resamples_by_drive_when_the_arms_drew_other_clips(tmp_path: Path) -> None:
    arm = [_draw(f"a{i}_0_1", 60) for i in range(10)]
    control = [_draw(f"c{i}_0_1", 30) for i in range(10)]
    out = pdc.evaluate(arm, control, OK, OK)
    assert out["mode"] == "unpaired, drive-level" and out["shared_clips"] == 0
    assert (out["n_compared_arm"], out["n_compared_control"]) == (10, 10)
    assert out["sn_k3"]["arm"] == out["all_draws"]["sn_k3"]["arm"] == pytest.approx(0.6)


def test_pooled_rule_compares_the_population_its_ci_describes() -> None:
    """Regression: with 8 of 10 clips shared, the CI was computed on the shared clips but the F1s on all clips."""
    arm = [_draw(f"s{i}_0_1", 60) for i in range(8)] + [_draw(f"a{i}_0_1", 0) for i in range(2)]
    control = [_draw(f"s{i}_0_1", 40) for i in range(8)] + [_draw(f"c{i}_0_1", 100) for i in range(2)]
    out = pdc.evaluate(arm, control, OK, OK)
    assert out["mode"] == "paired by clip" and (out["n_compared_arm"], out["n_compared_control"]) == (8, 8)
    assert out["sn_k3"]["arm"] == pytest.approx(0.6) and out["sn_k3"]["control"] == pytest.approx(0.4)
    assert out["sn_k3"]["ci95"][0] <= out["sn_k3"]["diff"] <= out["sn_k3"]["ci95"][1]
    # All draws, for information: (8 x 60 + 2 x 0) and (8 x 40 + 2 x 100) true positives over 10 x 200 points.
    assert out["all_draws"]["sn_k3"]["arm"] == pytest.approx(0.48)
    assert out["all_draws"]["sn_k3"]["control"] == pytest.approx(0.52)
    # 7 of 10 shared: neither pairing nor drive-level resampling describes both arms.
    partial = pdc.evaluate(arm[1:] + [_draw("a9_0_1", 0)], control, OK, OK)
    assert partial["verdict"] == "INCOMPLETE" and partial["mode"] == "partial overlap"
    # 9 of the arm's 10 clips are shared but only 9 of the control's 20: pairing needs >= 80% in BOTH arms.
    arm9 = [_draw(f"s{i}_0_1", 60) for i in range(9)] + [_draw("a0_0_1", 60)]
    control20 = [_draw(f"s{i}_0_1", 40) for i in range(9)] + [_draw(f"c{i}_0_1", 40) for i in range(11)]
    out = pdc.evaluate(arm9, control20, OK, OK)
    assert out["verdict"] == "INCOMPLETE" and out["shared_share_control"] == pytest.approx(0.45)
    assert "partial clip overlap" in out["reasons"][0]


def test_pooled_rule_needs_doppler_w1_of_the_compared_draws() -> None:
    """Regression: the Doppler W1 check used every draw of the windows while the F1s used only the compared draws."""
    better = [{**_draw(f"s{i}_0_1", 60), "n_pred": 100} for i in range(20)]
    wide = [{**_draw(f"s{i}_0_1", 30), "n_pred": 150} for i in range(20)]
    out = pdc.evaluate(better, wide, OK, OK)
    assert out["verdict"] == "PASS" and out["doppler"]["describes_compared_draws"]
    # 18 of 20 clips shared: the two dropped clips are in the results' Doppler W1 but not in the comparison.
    out = pdc.evaluate(better[:18] + [_draw("a0_0_1", 0)], wide[:18] + [_draw("c0_0_1", 0)], OK, OK)
    assert out["mode"] == "paired by clip" and out["n_compared_arm"] == 18
    assert out["verdict"] == "INCOMPLETE" and out["verdict_primary"] == "PASS"
    assert out["doppler"]["describes_compared_draws"] is False and "unshared clips" in out["reasons"][0]
    # A prefix or parity filter on the loaded draws.
    out = pdc.evaluate(better, wide, OK, OK, draws_filtered=True)
    assert out["verdict"] == "INCOMPLETE" and "prefix / parity" in out["reasons"][0]


def test_pooled_rule_needs_every_doppler_window_in_both_arms() -> None:
    """Regression: an arm with only a favourable w8k Doppler value used to pass against a 3-window control mean."""
    results = {
        "arm": {"w8k": {"dit": {"doppler_w1_true_a": 0.1}}},
        "ctl": {w: {"dit": {"doppler_w1_true_a": 0.3}} for w in ("w8k", "w9k", "w10k")},
        "nan": {w: {"dit": {"doppler_w1_true_a": float("nan") if w == "w9k" else 0.3}} for w in ("w8k", "w9k", "w10k")},
    }
    windows = ["w8k", "w9k", "w10k"]
    d_arm, d_ctl = pdc.doppler_w1(results, "arm", windows), pdc.doppler_w1(results, "ctl", windows)
    assert d_arm == {"mean": None, "windows": windows, "missing": ["w9k", "w10k"]}
    assert d_ctl["mean"] == pytest.approx(0.3) and d_ctl["missing"] == []
    assert pdc.doppler_w1(results, "nan", windows)["missing"] == ["w9k"]
    better = [_draw(f"d{i}_0_1", 60) for i in range(20)]
    wide = [{**_draw(f"d{i}_0_1", 30), "n_pred": 150} for i in range(20)]
    out = pdc.evaluate(better, wide, d_arm, d_ctl)
    assert out["verdict"] == "INCOMPLETE" and out["doppler"]["missing_arm"] == ["w9k", "w10k"]
    assert out["sn_k3"]["ok"] and out["doppler"]["ok"] is False
    assert pdc.evaluate(better, wide, d_ctl, d_ctl)["verdict"] == "PASS"


def test_arm_summary_tolerates_samples_with_no_points() -> None:
    """Regression: every horizon undefined (no point in any scan) used to crash in nanargmin."""
    row = {"n_gt": 0, "n_pred": 0, "scans": 1, "o_pred": 0, "o_ref": 0, "o_pred_hit": 0, "o_ref_hit": 0}
    samples = [{"key": f"d{i}_0_1", **{c: [dict(row)] * 12 for c in dsk.CONDITIONS}} for i in range(4)]
    with pytest.warns(RuntimeWarning):
        out = dsk.summarize_arm(samples, reps=5)
    strict = out["dit"]["strict"]
    assert strict["weakest"] is None and strict["weakest_h"] is None and strict["mean_over_h"] is None


def test_load_draws_sums_the_dit_scans_of_a_window(tmp_path: Path) -> None:
    sample = {"key": "d1_0_1", "prefix": 3, "dit": [{"n_pred": 2, "n_gt": 3, "sn_k3_tp": 1, "strict_tp": 1}] * 12,
              "real_lag1": [{"n_pred": 3, "n_gt": 3, "sn_k3_noel_tp": 2}] * 12}  # fmt: skip
    for it in (7000, 8000):
        dump = tmp_path / "dumps" / f"Iter{it:09d}" / "s_radar_kpi.npz"
        dump.parent.mkdir(parents=True)
        dump.write_bytes(b"dump")
        f = tmp_path / "arm" / f"Iter{it:09d}" / "s_radar_kpi.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps(sample))
        dsk.write_source_record(f, dump)
    (row,) = pdc.load_draws(tmp_path, "arm", 7500, 10000)
    assert (row["iter"], row["n_pred"], row["n_gt"], row["sn_k3_tp"]) == (8000, 24, 36, 12)
    assert pdc.load_draws(tmp_path, "arm", 7500, 10000, prefix="0") == []


def test_primary_verdict_is_f1_first_on_sn_k3_noel_with_the_ceiling_ratio() -> None:
    control = [_draw(f"d{i}_0_1", 30) for i in range(20)]  # F1 0.3 against a real-vs-real ceiling of 0.6
    # Better on sn_k3_noel only: sn_k3 and strict equal the control's.
    better = [{**_draw(f"d{i}_0_1", 60), "sn_k3_tp": 30, "strict_tp": 30} for i in range(20)]
    out = pdc.evaluate(better, control, OK, OK)
    assert out["sn_k3_noel"]["diff"] == pytest.approx(0.3) and out["sn_k3_noel"]["ok"]
    assert out["verdict_primary"] == "PASS"
    assert out["verdict"] == "FAIL"  # the previous full rule needs sn_k3 and strict
    ceiling = out["f1_over_ceiling"]
    assert [ceiling["arm"], ceiling["control"], ceiling["diff"]] == pytest.approx([1.0, 0.5, 0.5])
    assert ceiling["arm_ci95"] == pytest.approx([1.0, 1.0]) and ceiling["ci95"] == pytest.approx([0.5, 0.5])
    # Point ratio and Doppler W1 do not gate the primary verdict; a missing Doppler window only blocks the full rule.
    out = pdc.evaluate(better, control, _dop(None, ["w9k"]), OK)
    assert out["verdict_primary"] == "PASS" and out["verdict"] == "INCOMPLETE"
    assert pdc.evaluate(control, control, OK, OK)["verdict_primary"] == "FAIL"


def test_arm_summary_reports_the_dit_over_the_real_vs_real_ceiling(tmp_path: Path) -> None:
    samples = [_scan(tmp_path, "real", seed) for seed in range(4)]
    out = dsk.summarize_arm(samples, reps=20)
    assert out["dit"]["totals_primary"]["sn_k3_noel_f1"] == pytest.approx(1.0)
    ceiling = out["real_lag1"]["sn_k3_noel"]["pooled"]
    assert ceiling < 1.0  # the previous real scan is another realisation
    ratio = out["dit_over_real_lag1"]
    assert ratio["value"] == pytest.approx(1.0 / ceiling)
    assert ratio["ci95"][0] <= ratio["value"] <= ratio["ci95"][1]


def _pooled_primary_f1(cache: Path) -> float:
    return pdc.pooled_f1(pdc.load_draws(cache, "arm", 0, 10**9), pdc.PRIMARY)


def test_cache_drops_entries_whose_dump_was_removed(tmp_path: Path) -> None:
    """Regression: a removed dump's cache entry stayed in ``cached_samples`` / ``load_draws`` after a refresh."""
    dumps, cache = tmp_path / "dumps", tmp_path / "cache"
    perfect, noise = (dumps / "Iter000000500" / f"s{i}_radar_kpi.npz" for i in (1, 2))
    _write_dump(perfect, seed=1, generated="real")
    _write_dump(noise, seed=2, generated="noise")
    for job in dsk.pending_jobs("arm", dumps, cache, 0, 10**9):
        dsk._cache_one(job)
    assert len(dsk.cached_samples(cache, "arm")) == 2
    both = _pooled_primary_f1(cache)
    alone = tmp_path / "alone"
    dsk._cache_one((str(noise), str(alone / "arm" / "Iter000000500" / noise.with_suffix(".json").name)))
    noise_only = _pooled_primary_f1(alone)
    assert noise_only < 0.05 < 0.4 < both
    perfect.unlink()
    # Readers exclude the orphaned entry even before the cache is refreshed.
    with pytest.warns(UserWarning, match="1 cached entr"):
        (sample,) = dsk.cached_samples(cache, "arm")
    assert sample["key"] == "drive2_0_1"
    with pytest.warns(UserWarning):
        assert _pooled_primary_f1(cache) == noise_only
    # The counts refresh of the directory removes it: nothing to re-score, one entry left, no warning.
    # 1 of 2 entries exceeds the 20% removal cap: refused without ``prune``.
    with pytest.raises(ValueError, match="1 of 2 cached entries"):
        dsk.remove_orphans("arm", dumps, cache, 0, 10**9)
    assert len(list((cache / "arm").rglob("*.json"))) == 2
    assert dsk.remove_orphans("arm", dumps, cache, 0, 10**9, prune=True) == [
        cache / "arm" / "Iter000000500" / "s1_radar_kpi.json"
    ]
    assert dsk.pending_jobs("arm", dumps, cache, 0, 10**9) == []
    assert len(list((cache / "arm").rglob("*.json"))) == 1 and len(list((cache / "arm").rglob("*.src"))) == 1
    assert _pooled_primary_f1(cache) == noise_only
    # Entries outside the refreshed iteration range are kept.
    _write_dump(perfect, seed=1, generated="real")
    for job in dsk.pending_jobs("arm", dumps, cache, 0, 10**9):
        dsk._cache_one(job)
    perfect.unlink()
    assert dsk.remove_orphans("arm", dumps, cache, 600, 700) == []


def test_cache_readers_refuse_entries_without_a_source_record(tmp_path: Path) -> None:
    path = tmp_path / "dumps" / "Iter000000500" / "s1_radar_kpi.npz"
    _write_dump(path, seed=1, generated="real")
    (job,) = dsk.pending_jobs("arm", tmp_path / "dumps", tmp_path / "cache", 0, 10**9)
    dsk._cache_one(job)
    Path(job[1]).with_suffix(".src").write_text("123:456")  # the previous size:mtime record has no path
    with pytest.raises(ValueError, match="no source record"):
        dsk.cached_samples(tmp_path / "cache", "arm")
    with pytest.raises(ValueError, match="no source record"):
        pdc.load_draws(tmp_path / "cache", "arm", 0, 10**9)
    assert dsk.pending_jobs("arm", tmp_path / "dumps", tmp_path / "cache", 0, 10**9) == [job]


def _exposure(easy: int, hard: int) -> list[dict]:
    """10 easy clips (F1 0.8) with ``easy`` draws each and 10 hard clips (F1 0.2) with ``hard`` draws each."""
    return [_draw(f"e{i}_0_1", 80) for i in range(10) for _ in range(easy)] + [
        _draw(f"h{i}_0_1", 20) for i in range(10) for _ in range(hard)
    ]


def test_pooled_rule_weights_every_clip_equally_whatever_its_draw_count() -> None:
    """Regression: identical per-clip F1s in both arms, but the arm drew easy clips 10x and the control hard clips 10x;
    pooling over draws gave 0.7455 vs 0.2545, delta +0.4909, CI [+0.4422, +0.4909], PASS."""
    arm, control = _exposure(10, 1), _exposure(1, 10)
    assert pdc.pooled_f1(arm, "sn_k3_noel") == pytest.approx(0.7455, abs=1e-4)  # the per-draw pooling
    out = pdc.evaluate(arm, control, OK, OK)
    assert out["mode"] == "paired by clip" and (out["n_compared_arm"], out["n_compared_control"]) == (110, 110)
    assert out["verdict_primary"] == "FAIL"
    for m in ("sn_k3_noel", "sn_k3", "strict"):
        assert [out[m]["arm"], out[m]["control"], out[m]["diff"]] == pytest.approx([0.5, 0.5, 0.0])
        assert out[m]["ci95"] == pytest.approx([0.0, 0.0]) and out[m]["ok"] is False
    assert out["clips_compared"] == {"arm": 20, "control": 20}
    assert out["draws_per_clip"] == {"arm": [1, 10], "control": [1, 10]}
    assert out["all_draws"]["sn_k3_noel"] == pytest.approx({"arm": 0.5, "control": 0.5})
    # The Doppler W1 results weight draws, the F1s weight clips: the full rule cannot be decided.
    assert out["verdict"] == "INCOMPLETE" and out["doppler"]["describes_compared_draws"] is False
    assert any("draws per clip" in r for r in out["reasons"])
    # A real per-clip difference under the same exposure is still detected.
    better = [{**r, "sn_k3_noel_tp": r["sn_k3_noel_tp"] + 10} for r in _exposure(1, 10)]
    out = pdc.evaluate(better, control, OK, OK)
    assert out["sn_k3_noel"]["diff"] == pytest.approx(0.1) and out["verdict_primary"] == "PASS"
    # The point ratio weights clips too: 10 x 1.5 vs 1 x 0.5 draws per clip is a median over 10 + 10 clips.
    wide = [{**r, "n_pred": 150 if r["key"][0] == "e" else 50} for r in _exposure(10, 1)]
    assert pdc.point_ratio(pdc.clip_units(wide)) == pytest.approx(1.0)


def test_pooled_rule_drive_level_weights_clips_equally() -> None:
    """Unpaired: a clip's repeated draws count once; drives are resampled with their clips (not normalised)."""
    arm = [_draw(f"a{i}_0_1", 80) for i in range(10) for _ in range(5)] + [_draw(f"b{i}_0_1", 20) for i in range(10)]
    control = [_draw(f"c{i}_0_1", 50) for i in range(20)]
    out = pdc.evaluate(arm, control, OK, OK)
    assert out["mode"] == "unpaired, drive-level"
    assert out["sn_k3_noel"]["arm"] == pytest.approx(0.5) and out["sn_k3_noel"]["diff"] == pytest.approx(0.0)
    assert out["clips_compared"] == {"arm": 20, "control": 20}
    assert out["verdict_primary"] == "FAIL" and out["verdict"] == "INCOMPLETE"


def test_pooled_rule_is_unchanged_by_equal_draws_per_clip() -> None:
    """With the same number of draws per clip, clip weighting is draw pooling: F1s, CIs, point ratios and verdicts are
    identical to pooling every draw (computed here by the per-draw reference below)."""
    rng = np.random.default_rng(3)

    def draws(prefix: str, n_clips: int, per_clip: int) -> list[dict]:
        out = []
        for i in range(n_clips):
            for _ in range(per_clip):
                n_gt, n_pred = (int(v) for v in rng.integers(20, 200, 2))
                tp = int(rng.integers(0, min(n_gt, n_pred)))
                out.append({**_draw(f"{prefix}{i % 7}_{i}_1", 0), "n_pred": n_pred, "n_gt": n_gt,
                            "sn_k3_noel_tp": tp, "sn_k3_tp": tp // 2, "strict_tp": tp // 3,
                            "ceiling_tp": tp // 2 + 5, "ceiling_n_pred": n_gt, "ceiling_n_gt": n_gt})  # fmt: skip
        return out

    def per_draw(arm: list[dict], control: list[dict], paired: bool) -> dict:
        """The previous rule: pooled over draws, resampling clips (paired) or drives (unpaired) with all their draws."""
        r = np.random.default_rng(0)
        f1 = {m: (pdc.pooled_f1(arm, m), pdc.pooled_f1(control, m)) for m in ("sn_k3_noel", "sn_k3", "strict")}
        diffs: dict = {m: [] for m in f1}

        def groups(rows: list[dict], field: str) -> dict:
            g: dict = {}
            for row in rows:
                g.setdefault(row[field], []).append(row)
            return g

        if paired:
            ga, gc = groups(arm, "key"), groups(control, "key")
            shared = sorted(set(ga) & set(gc))
            for _ in range(2000):
                ks = r.choice(len(shared), len(shared))
                ra = [x for i in ks for x in ga[shared[i]]]
                rc = [x for i in ks for x in gc[shared[i]]]
                for m in diffs:
                    diffs[m].append(pdc.pooled_f1(ra, m) - pdc.pooled_f1(rc, m))
        else:
            ga, gc = list(groups(arm, "drive").values()), list(groups(control, "drive").values())
            for _ in range(2000):
                ra = [x for i in r.choice(len(ga), len(ga)) for x in ga[i]]
                rc = [x for i in r.choice(len(gc), len(gc)) for x in gc[i]]
                for m in diffs:
                    diffs[m].append(pdc.pooled_f1(ra, m) - pdc.pooled_f1(rc, m))
        ratio = [float(np.median([x["n_pred"] / x["n_gt"] for x in rows])) for rows in (arm, control)]
        ci = {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for m, v in diffs.items()}
        return {"f1": f1, "ci": ci, "ratio": ratio}

    for per_clip in (1, 3):
        paired_arm, paired_ctl = draws("s", 25, per_clip), draws("s", 25, per_clip)
        unpaired_arm, unpaired_ctl = draws("a", 25, per_clip), draws("c", 30, per_clip)
        for arm, control, paired in ((paired_arm, paired_ctl, True), (unpaired_arm, unpaired_ctl, False)):
            out, ref = pdc.evaluate(arm, control, OK, OK), per_draw(arm, control, paired)
            for m, (a, c) in ref["f1"].items():
                assert (out[m]["arm"], out[m]["control"]) == (a, c)  # exact
                assert out[m]["ci95"] == ref["ci"][m]
            assert [out["point_ratio"]["arm"], out["point_ratio"]["control"]] == ref["ratio"]
            assert out["doppler"]["describes_compared_draws"]


def test_counts_refresh_never_erases_the_cache_of_a_missing_or_empty_dump_directory(tmp_path: Path) -> None:
    """Regression: a mistyped or unmounted dump directory gave no dumps in scope, and every cached entry was removed."""
    dumps, cache = tmp_path / "dumps", tmp_path / "cache"
    for seed in range(10):
        _write_dump(dumps / "Iter000000500" / f"s{seed}_radar_kpi.npz", seed=seed, generated="real")
    for job in dsk.pending_jobs("arm", dumps, cache, 0, 10**9):
        dsk._cache_one(job)
    entries = sorted((cache / "arm").rglob("*"))
    assert len(entries) == 1 + 2 * 10  # the Iter directory, one .json and one .src per dump
    # A path that does not exist (typo, drive not mounted) or is a file: refused, nothing removed, even with prune.
    for bad in (tmp_path / "dumsp", dumps / "Iter000000500" / "s0_radar_kpi.npz"):
        for prune in (False, True):
            with pytest.raises(FileNotFoundError, match="does not exist or is not a directory"):
                dsk.remove_orphans("arm", bad, cache, 0, 10**9, prune=prune)
    assert sorted((cache / "arm").rglob("*")) == entries
    # An existing but empty directory (the mount point of an unmounted drive): above the cap, refused.
    mount = tmp_path / "mnt"
    mount.mkdir()
    with pytest.raises(ValueError, match="10 of 10 cached entries"):
        dsk.remove_orphans("arm", mount, cache, 0, 10**9)
    assert sorted((cache / "arm").rglob("*")) == entries
    # Two of ten dumps removed is within the cap; more needs prune.
    for seed in (0, 1):
        (dumps / "Iter000000500" / f"s{seed}_radar_kpi.npz").unlink()
    assert len(dsk.remove_orphans("arm", dumps, cache, 0, 10**9)) == 2
    (dumps / "Iter000000500" / "s2_radar_kpi.npz").unlink()
    (dumps / "Iter000000500" / "s3_radar_kpi.npz").unlink()
    with pytest.raises(ValueError, match="2 of 8"):
        dsk.remove_orphans("arm", dumps, cache, 0, 10**9)
    assert len(dsk.remove_orphans("arm", dumps, cache, 0, 10**9, prune=True)) == 2
    assert len(dsk.cached_samples(cache, "arm")) == 6

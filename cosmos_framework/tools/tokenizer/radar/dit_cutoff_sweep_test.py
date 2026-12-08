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
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.tools.tokenizer.radar import dit_cutoff_sweep as cs
from cosmos_framework.tools.tokenizer.radar.dit_headline_kpi import HISTORY_FIELD, Floor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CUTOFFS = [0.1, 0.3, 0.5, 0.7]
NO_FLOOR = Floor(0, 0, 0, 0)


def _clip(key: str, moving_best: int = 0, static_best: int = 2, scans: int = 12, density: int = 2) -> dict:
    """A clip with 20 real moving and 80 real stationary points. Each set's matches peak at its ``*_best`` cut-off,
    and generated points fall as the cut-off rises (3 of every 4 kept points are stationary)."""
    gen_m = [30, 20, 12, 10]
    gen_s = [120, 80, 70, 40]
    tp_m = [16 if i == moving_best else 8 for i in range(4)]
    tp_s = [60 if i == static_best else 30 for i in range(4)]
    row = {
        "key": key,
        "cutoffs": CUTOFFS,
        "density_cutoff": CUTOFFS[density],
        "scans": scans,
        "real_points": 100,
        "real_points_moving": 20,
        "ceiling_tp": 50,
        "ceiling_npred": 100,
        "ceiling_ngt": 100,
        # matched pairs: a moving real point is always matched by a moving generated point here
        "sweep_tp": [m + s for m, s in zip(tp_m, tp_s)],
        "sweep_npred": [m + s for m, s in zip(gen_m, gen_s)],
        "sweep_tp_real_moving": tp_m,
        "sweep_tp_gen_moving": tp_m,
        "sweep_npred_moving": gen_m,
    }
    for name in cs.SWEEP:
        row[f"density_{name}"] = row[f"sweep_{name}"][density]
    return row


def _counts(rows: list[dict]) -> cs.Counts:
    return cs.Counts({r["key"]: r for r in rows})


def test_moving_and_stationary_curves_peak_at_their_own_cutoffs() -> None:
    c = _counts([_clip("d1_0_1")])
    m = cs.sweep_metrics(c.pooled(c.keys), c.cutoffs)
    assert m["moving"]["cutoff_at_max"] == 0.1 and m["stationary"]["cutoff_at_max"] == 0.5
    assert m["moving"]["max_f1"] == pytest.approx(32 / 50)
    assert m["moving"]["ratio_at_max"] == pytest.approx(30 / 20)
    assert m["stationary"]["max_f1"] == pytest.approx(120 / 150)
    assert m["stationary"]["ratio_at_max"] == pytest.approx(70 / 80)
    overall = 2 * np.array([16 + 30, 8 + 30, 8 + 60, 8 + 30]) / (np.array([150, 100, 82, 50]) + 100)
    np.testing.assert_allclose(m["overall"]["f1_curve"], overall)
    assert m["overall"]["cutoff_at_max"] == CUTOFFS[int(np.argmax(overall))]


def test_density_point_and_headline() -> None:
    c = _counts([_clip("d1_0_1", density=1)])
    m = cs.sweep_metrics(c.pooled(c.keys), c.cutoffs)
    assert m["moving"]["density_f1"] == pytest.approx(16 / 40)
    assert m["moving"]["density_ratio"] == pytest.approx(1.0)
    assert m["overall"]["density_f1"] == pytest.approx(2 * 38 / 200)
    assert m["overall"]["density_headline"] == pytest.approx((2 * 38 / 200) / 0.5)
    assert m["moving"]["max_minus_density_f1"] == pytest.approx(32 / 50 - 16 / 40)


def test_floor_marks_the_small_moving_set_indicative() -> None:
    c = _counts([_clip(f"d{i}_0_1") for i in range(10)])  # 120 scans, 200 moving / 800 stationary real points
    out = cs.arm_report(c, c.keys, Floor(scans=100, real_points=500, clips=10, drives=10), reps=50, seed=0)
    assert out["point_sets"]["moving"]["grade"] == "indicative"
    assert out["point_sets"]["stationary"]["grade"] == "decision-grade"
    assert out["point_sets"]["overall"]["real_points"] == 1000
    assert out["cutoff_gap_moving_minus_stationary"]["grade"] == "indicative"
    one_drive = _counts([_clip(f"d0_{i}_{i + 1}") for i in range(10)])  # the same counts, all from one drive
    out = cs.arm_report(one_drive, one_drive.keys, Floor(scans=100, real_points=500, clips=10, drives=2), 50, 0)
    assert out["point_sets"]["stationary"]["grade"] == "indicative"


def test_cutoff_gap_has_a_bootstrap_ci() -> None:
    c = _counts([_clip(f"d{i}_0_1") for i in range(20)])
    gap = cs.arm_report(c, c.keys, NO_FLOOR, reps=100, seed=0)["cutoff_gap_moving_minus_stationary"]
    assert gap["value"] == pytest.approx(-0.4)
    assert gap["ci95"] == pytest.approx([-0.4, -0.4])  # every clip agrees, so every resample does


def test_paired_comparison_and_subsets() -> None:
    history = {f"d{i}_0_1": (0 if i < 12 else 3) for i in range(20)}
    better = _counts(
        [
            {
                **_clip(k),
                "sweep_tp_real_moving": [20, 8, 8, 8],
                "sweep_tp_gen_moving": [20, 8, 8, 8],
                "sweep_tp": [50, 38, 68, 38],
            }
            for k in history
        ]
    )
    same = _counts([_clip(k) for k in history])
    res = cs.score(
        {"new": better, "ctl": same, "twin": same}, history, [("new", "ctl"), ("twin", "ctl")], reps=100, floor=NO_FLOOR
    )
    assert list(res["pairs"]["new-vs-ctl"]) == ["no_prefix", "prefix", "all"]
    assert [res["pairs"]["new-vs-ctl"][s]["clips"] for s in ("no_prefix", "prefix", "all")] == [12, 8, 20]
    mv = res["pairs"]["new-vs-ctl"]["all"]["point_sets"]["moving"]
    assert mv["max_f1"]["diff"] == pytest.approx(40 / 50 - 32 / 50)
    assert mv["max_f1"]["ci95"][0] > 0 and mv["max_f1_verdict"] == "A higher"
    twin = res["pairs"]["twin-vs-ctl"]["all"]["point_sets"]["overall"]
    assert twin["max_f1"]["diff"] == 0 and twin["ap"]["ci95"] == [0.0, 0.0]
    assert res["arms"]["new"]["no_prefix"]["clips"] == 12
    assert res["pairs"]["new-vs-ctl"]["all"]["clips_with_other_real_scans"] == 0


def test_a_pair_on_other_real_scans_is_reported() -> None:
    """Same scan count, other real points (e.g. host vs sensor time base): matched by clip, not by scan, and said so."""
    history = {"d1_0_1": 0, "d2_0_1": 0}
    a = _counts([_clip(k) for k in history])
    b = _counts([_clip("d1_0_1"), {**_clip("d2_0_1"), "real_points": 101, "ceiling_npred": 101, "ceiling_ngt": 101}])
    res = cs.score({"a": a, "b": b}, history, [("a", "b")], reps=10, floor=NO_FLOOR)
    assert res["pairs"]["a-vs-b"]["all"]["clips_with_other_real_scans"] == 1
    assert "other real scans on 1 clips" in cs.format_table(res)


def test_mismatched_grids_and_scans_are_errors() -> None:
    history = {"d1_0_1": 0, "d2_0_1": 0}
    a = _counts([_clip(k) for k in history])
    b = _counts([_clip("d1_0_1"), _clip("d2_0_1", scans=6)])
    with pytest.raises(ValueError, match="different scored scans"):
        cs.score({"a": a, "b": b}, history, [("a", "b")], reps=10, floor=NO_FLOOR)
    other = _counts([{**_clip(k), "cutoffs": [0.2, 0.4, 0.6, 0.8]} for k in history])
    with pytest.raises(ValueError, match="different cut-off grids"):
        cs.score({"a": a, "o": other}, history, [("a", "o")], reps=10, floor=NO_FLOOR)
    with pytest.raises(ValueError, match="differ from the other clips"):
        _counts([_clip("d1_0_1"), {**_clip("d2_0_1"), "density_cutoff": 0.7}])
    with pytest.raises(ValueError, match="strictly increasing"):
        _counts([{**_clip("d1_0_1"), "cutoffs": [0.5, 0.3, 0.1, 0.7]}])


def test_records_without_a_scored_scan_do_not_count_toward_a_point_sets_floor() -> None:
    """One real clip plus 49 all-zero records (other drives) stay indicative under a 50-clip, 50-drive floor."""
    empty = {name: [0] * len(CUTOFFS) if name.startswith("sweep_") else 0 for name in _clip("x_0_1")}
    rows = [_clip("d0_0_1")] + [{**empty, "key": f"d{i}_0_1", "cutoffs": CUTOFFS, "density_cutoff": CUTOFFS[2]}
                                for i in range(1, 50)]  # fmt: skip
    c = _counts(rows)
    report = cs.arm_report(c, c.keys, Floor(scans=1, real_points=1, clips=50, drives=50), reps=10, seed=0)
    for point_set in ("overall", "moving", "stationary"):
        size = report["point_sets"][point_set]["sample_size"]
        assert (size["clips"], size["drives"]) == (1, 1) and report["point_sets"][point_set]["grade"] == "indicative"
    assert (report["clips"], report["drives"]) == (1, 1)  # the shown sample is the scored one, as graded
    pair = cs.pair_report(c, c, c.keys, Floor(scans=1, real_points=1, clips=50, drives=50), reps=10, seed=0)
    assert (pair["clips"], pair["drives"]) == (1, 1)


def test_empty_records_neither_pair_nor_join_the_sweeps_bootstrap() -> None:
    empty = {name: [0] * len(CUTOFFS) if name.startswith("sweep_") else 0 for name in _clip("x_0_1")}
    empty |= {"cutoffs": CUTOFFS, "density_cutoff": CUTOFFS[2]}
    scored = [_clip(f"d{i}_0_1", moving_best=i % 2, static_best=1 + (i // 2) % 2) for i in range(6)]
    history = {f"d{i}_0_1": 0 for i in range(12)}
    a = _counts(scored)
    placeholder = _counts([{**empty, "key": "d0_0_1"}, *scored[1:]])  # arm b: a placeholder where a scored d0
    res = cs.score({"a": a, "b": placeholder}, history, [("a", "b")], reps=20, floor=NO_FLOOR)
    pair = res["pairs"]["a-vs-b"]["all"]
    assert (pair["clips"], pair["clips_only_in_a"], pair["clips_only_in_b"]) == (5, 1, 0)
    note = "(paired on 5 shared scored clips; 1 only in A, 0 only in B)"
    table = cs.format_table(cs.move_below_floor_to_appendix(res))
    pair_rows = [line for line in table.splitlines() if line.startswith("a-vs-b") and "All clips" in line]
    assert len(pair_rows) == 3 and all(line.endswith(note) for line in pair_rows)  # beside each point set's row
    high = Floor(scans=0, real_points=0, clips=50, drives=50)  # the pair goes to the appendix: the note goes with it
    withheld = cs.format_table(
        cs.move_below_floor_to_appendix(
            cs.score({"a": a, "b": placeholder}, history, [("a", "b")], reps=20, floor=high)
        )
    )
    pair_rows = [line for line in withheld.splitlines() if line.startswith("a-vs-b") and "All clips" in line]
    assert len(pair_rows) == 6 and all(note in line for line in pair_rows)  # 3 main "(below)" rows, 3 appendix rows
    padded = _counts([*scored, *({**empty, "key": f"d{i}_0_1"} for i in range(6, 12))])  # empty records, own drives
    base = cs.score({"a": a, "b": a}, history, [("a", "b")], reps=20, floor=NO_FLOOR)
    more = cs.score({"a": padded, "b": padded}, history, [("a", "b")], reps=20, floor=NO_FLOOR)
    assert more["arms"]["a"]["all"] == base["arms"]["a"]["all"]
    assert more["pairs"]["a-vs-b"]["all"] == base["pairs"]["a-vs-b"]["all"]


def test_sweep_counters_must_be_whole_counts() -> None:
    with pytest.raises(ValueError, match="not whole counts: \\['scans'\\]"):
        _counts([{**_clip("d1_0_1"), "scans": 11.5}])


@pytest.mark.parametrize(
    "cutoffs", [[-0.1, 0.3, 1.2, 2.0], [0.0, 0.3, 0.6, 0.9], [0.1, 0.3, 0.6, 1.0], [0.1, 0.3, 0.6, float("inf")]]
)
def test_a_cutoff_grid_outside_zero_to_one_is_an_invalid_count_file(cutoffs: list[float]) -> None:
    with pytest.raises(ValueError, match="every cut-off must lie strictly between 0 and 1"):
        _counts([{**_clip(k), "cutoffs": cutoffs, "density_cutoff": 0.3} for k in ("d1_0_1", "d2_0_1")])


@pytest.mark.parametrize("density_cutoff", [-0.2, 0.0, 1.0, 2.0, float("nan")])
def test_a_density_cutoff_outside_zero_to_one_is_an_invalid_count_file(density_cutoff: float) -> None:
    with pytest.raises(ValueError, match="density_cutoff must lie strictly between 0 and 1"):
        _counts([{**_clip(k), "density_cutoff": density_cutoff} for k in ("d1_0_1", "d2_0_1")])


def test_a_record_without_a_scored_scan_but_with_points_is_an_error() -> None:
    with pytest.raises(ValueError, match="clip d1_0_1: no scored scan, but nonzero counters"):
        _counts([{**_clip("d1_0_1"), "scans": 0}])


def test_inconsistent_counts_and_a_zero_ceiling_are_errors() -> None:
    bad = _clip("d1_0_1")
    bad["sweep_tp"] = [
        m + 81 for m in bad["sweep_tp_real_moving"]
    ]  # more stationary matches than stationary real points
    with pytest.raises(ValueError, match="inconsistent counts"):
        _counts([bad])
    negative = _clip("d1_0_1")
    negative["sweep_tp"] = [-10] * len(negative["sweep_tp"])  # passes every upper bound, F1 would be negative
    negative["sweep_tp_real_moving"] = negative["sweep_tp_gen_moving"] = [-10] * len(negative["sweep_tp"])
    with pytest.raises(ValueError, match="negative or not finite: \\['sweep_tp'"):
        _counts([negative])
    for scans in (-12, float("nan"), float("inf")):  # a scan count is checked like every other counter
        with pytest.raises(ValueError, match="negative or not finite: \\['scans'\\]"):
            _counts([{**_clip("d1_0_1"), "scans": scans}])
    with pytest.raises(ValueError, match="ceiling_ngt == real_points"):
        _counts([{**_clip("d1_0_1"), "ceiling_npred": 200, "ceiling_ngt": 200}])  # ceiling scored other real scans
    flat = _counts([{**_clip(k), "ceiling_tp": 0} for k in ("d1_0_1", "d2_0_1")])
    with pytest.raises(ValueError, match="ceiling is zero"):
        cs.arm_report(flat, flat.keys, NO_FLOOR, reps=10, seed=0)


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keys = [f"d{i}_0_1" for i in range(6)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, HISTORY_FIELD: i % 2} for i, k in enumerate(keys)]}))
    for arm in ("new", "ctl"):
        for i, k in enumerate(keys):
            f = tmp_path / arm / f"part{i % 2}" / f"{i}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_clip(k)))
    (tmp_path / "ctl" / "dup.json").write_text(json.dumps(_clip(keys[0])))
    with pytest.raises(ValueError, match="appears twice"):
        cs.load_sweep_counts(tmp_path / "ctl")
    (tmp_path / "ctl" / "dup.json").unlink()
    out = tmp_path / "out.json"
    argv = [
        "--manifest",
        str(manifest),
        "--counts",
        f"new={tmp_path / 'new'}",
        "--counts",
        f"ctl={tmp_path / 'ctl'}",
        "--pair",
        "new:ctl",
        "--reps",
        "20",
        "--out",
        str(out),
    ]
    assert cs.main(argv) == 0
    res = json.loads(out.read_text())
    assert res["arms"]["new"]["cutoffs"] == CUTOFFS
    assert list(res["arms"]["new"]["all"]["point_sets"]) == ["moving", "stationary", "overall"]
    assert res["arms"]["new"]["all"]["point_sets"]["moving"]["grade"] == "indicative"  # default floor: 100k points
    text = capsys.readouterr().out
    assert "cut-off gap, moving - stationary" in text and cs.APPENDIX_LABEL in text
    # Six clips are below the display floor: no density-matched headline in the main blocks, only in the appendix.
    assert res["arms"]["new"]["all"]["point_sets"]["overall"]["grade"] == "indicative"
    assert res["arms"]["new"]["all"]["density_headline"] is None
    appendix_headline = res[cs.APPENDIX]["arms"]["new"]["all"]["density_headline"]
    overall_size = res[cs.APPENDIX]["arms"]["new"]["all"]["point_sets"]["overall"]["sample_size"]
    assert appendix_headline["value"] is not None and appendix_headline["floor_ok"] is False
    assert appendix_headline["sample_size"] == overall_size  # each appendix entry carries its sample size
    assert any("density-matched headline" in row and "real pts" in row for row in text.splitlines())
    assert cs.APPENDIX in res["meta"]["below_floor"]
    assert cs.main([*argv, "--show-below-floor"]) == 0  # accepted, no effect
    assert json.loads(out.read_text())["arms"]["new"]["all"]["density_headline"] is None


def test_indicative_numbers_move_to_the_appendix_and_decision_grade_ones_stay() -> None:
    """The moving set of 10 clips is below the floor, the stationary set is not (as in the floor test above)."""
    c = _counts([_clip(f"d{i}_0_1") for i in range(10)])
    history = {k: 0 for k in c.keys}
    floor = Floor(scans=100, real_points=500, clips=10, drives=10)
    raw = cs.score({"new": c, "ctl": c}, history, [("new", "ctl")], reps=20, floor=floor)
    res = cs.move_below_floor_to_appendix(raw)
    arm, raw_arm = res["arms"]["new"]["all"], raw["arms"]["new"]["all"]
    assert arm["point_sets"]["stationary"] == raw_arm["point_sets"]["stationary"]  # decision-grade: unchanged
    assert arm["density_headline"] == raw_arm["density_headline"]  # the overall set is decision-grade too
    moving = arm["point_sets"]["moving"]
    assert all(moving[k] is None for k in cs.ARM_SET_KEYS) and moving["grade"] == "indicative"
    assert arm["cutoff_gap_moving_minus_stationary"]["value"] is None
    entry = res[cs.APPENDIX]["arms"]["new"]["all"]
    assert (entry["clips"], entry["drives"], entry["scans"]) == (10, 10, 120)
    moved = entry["point_sets"]["moving"]
    assert moved["floor_ok"] is False and moved["sample_size"] == {
        "clips": 10,
        "drives": 10,
        "scans": 120,
        "real_points": 200,
    }
    assert all(moved[k] == raw_arm["point_sets"]["moving"][k] for k in cs.ARM_SET_KEYS)
    gap_entry = entry["cutoff_gap_moving_minus_stationary"]
    assert gap_entry["value"] == raw_arm["cutoff_gap_moving_minus_stationary"]["value"]
    assert gap_entry["sample_size"] == {
        "moving": {"clips": 10, "drives": 10, "scans": 120, "real_points": 200},
        "stationary": {"clips": 10, "drives": 10, "scans": 120, "real_points": 800},
    }
    assert "stationary" not in entry["point_sets"] and "density_headline" not in entry
    pair = res["pairs"]["new-vs-ctl"]["all"]["point_sets"]
    raw_pair = raw["pairs"]["new-vs-ctl"]["all"]["point_sets"]
    assert pair["overall"] == raw_pair["overall"]
    assert all(pair["moving"][k] is None for k in cs.PAIR_SET_KEYS)
    pair_entry = res[cs.APPENDIX]["pairs"]["new-vs-ctl"]["all"]["point_sets"]["moving"]
    assert pair_entry["max_f1"] == raw_pair["moving"]["max_f1"] and pair_entry["sample_size"]["a"]["clips"] == 10
    text = cs.format_table(res)
    main_table, label, appendix_text = text.partition(cs.APPENDIX_LABEL)
    assert label and "moving      (below the display floor: in the appendix)" in main_table
    assert "200 real pts" in appendix_text
    gap_row = next(line for line in appendix_text.splitlines() if "cut-off gap" in line)
    assert "moving: 10 clips, 10 drives, 120 scans, 200 real pts" in gap_row
    assert "stationary: 10 clips, 10 drives, 120 scans, 800 real pts" in gap_row
    json.dumps(res, allow_nan=False)


def test_max_recall_is_the_highest_recall_on_the_grid() -> None:
    """A moving set whose real points are matched by moving points only above the lowest cut-off (the lowest cut-off's
    matches went to stationary real points): the AP area ends at the highest recall, and max_recall says so."""
    row = _clip("d1_0_1")
    row["sweep_tp_real_moving"] = [0, 16, 8, 8]
    row["sweep_tp_gen_moving"] = [0, 16, 8, 8]
    row["density_tp_real_moving"] = row["density_tp_gen_moving"] = 8
    c = _counts([row])
    moving = cs.arm_report(c, c.keys, NO_FLOOR, reps=10, seed=0)["point_sets"]["moving"]
    assert moving["max_recall"] == pytest.approx(16 / 20)
    assert moving["ap"] > 0


def test_the_moving_floor_counts_only_drives_with_moving_points() -> None:
    """Moving points on 2 drives only: the other 8 drives do not make the moving set decision-grade."""
    rows = [_clip(f"d{i}_0_1") for i in range(10)]
    for r in rows[2:]:
        r.update(real_points_moving=0, sweep_tp_real_moving=[0] * 4, sweep_tp_gen_moving=[0] * 4)
        r.update(sweep_npred_moving=[0] * 4, density_tp_real_moving=0, density_tp_gen_moving=0, density_npred_moving=0)
    c = _counts(rows)
    floor = Floor(scans=0, real_points=10, clips=0, drives=3)
    out = cs.arm_report(c, c.keys, floor, reps=10, seed=0)
    assert out["point_sets"]["moving"]["grade"] == "indicative"
    assert out["point_sets"]["stationary"]["grade"] == "decision-grade"
    by_scans = Floor(scans=30, real_points=10, clips=0, drives=0)  # 120 scans in all, 24 of them on clips with movers
    out = cs.arm_report(c, c.keys, by_scans, reps=10, seed=0)
    assert out["point_sets"]["moving"]["grade"] == "indicative"
    assert out["point_sets"]["stationary"]["grade"] == "decision-grade"
    pair = cs.score({"a": c, "b": c}, {k: 0 for k in c.keys}, [("a", "b")], reps=10, floor=floor)
    assert pair["pairs"]["a-vs-b"]["all"]["point_sets"]["moving"]["grade"] == "indicative"


def test_a_ci_no_bootstrap_rep_defines_is_none_and_still_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every resample empty (as can happen for a tiny appendix set): CIs and the verdict are None, not NaN."""
    assert cs._ci(np.array([np.nan, np.inf, np.nan])) is None
    assert cs._ci(np.array([1.0, np.nan, 3.0])) == pytest.approx([1.05, 2.95])
    c = _counts([_clip(f"d{i}_0_1") for i in range(4)])
    point_metrics = cs.sweep_metrics

    def undefined_reps(counts: dict, cutoffs: np.ndarray) -> dict:
        m = point_metrics(counts, cutoffs)
        if np.ndim(counts["scans"]) == 0:  # the point estimate
            return m
        return {
            s: {k: np.full_like(np.asarray(v, dtype=float), np.nan) for k, v in sets.items()} for s, sets in m.items()
        }

    monkeypatch.setattr(cs, "sweep_metrics", undefined_reps)
    res = cs.score({"a": c, "b": c}, {k: 0 for k in c.keys}, [("a", "b")], reps=5, floor=NO_FLOOR)
    gap = res["arms"]["a"]["all"]["cutoff_gap_moving_minus_stationary"]
    pair = res["pairs"]["a-vs-b"]["all"]["point_sets"]["moving"]
    assert gap["ci95"] is None and pair["max_f1"]["ci95"] is None and pair["max_f1_verdict"] is None
    json.dumps(res, allow_nan=False)
    text = cs.format_table(cs.move_below_floor_to_appendix(res))
    assert "n/a" in text


def test_the_cutoff_gap_needs_both_point_sets_to_meet_the_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gap is moving minus stationary: a decision-grade moving set with an indicative stationary one is not enough."""
    c = _counts([_clip(f"d{i}_0_1") for i in range(10)])
    grades = {"moving": "decision-grade", "stationary": "indicative", "overall": "decision-grade"}
    monkeypatch.setattr(cs, "_set_grade", lambda counts, keys, point_set, real, floor: grades[point_set])
    raw = cs.score({"a": c}, {k: 0 for k in c.keys}, [], reps=10, floor=NO_FLOOR)
    assert raw["arms"]["a"]["all"]["cutoff_gap_moving_minus_stationary"]["grade"] == "indicative"
    res = cs.move_below_floor_to_appendix(raw)
    assert res["arms"]["a"]["all"]["cutoff_gap_moving_minus_stationary"]["value"] is None
    assert res[cs.APPENDIX]["arms"]["a"]["all"]["cutoff_gap_moving_minus_stationary"]["value"] == pytest.approx(-0.4)
    grades.update(stationary="decision-grade")
    both = cs.score({"a": c}, {k: 0 for k in c.keys}, [], reps=10, floor=NO_FLOOR)
    assert both["arms"]["a"]["all"]["cutoff_gap_moving_minus_stationary"]["grade"] == "decision-grade"


def test_appendix_pair_rows_give_the_paired_sample_sizes_and_the_old_flag_says_it_is_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = [f"d{i}_0_1" for i in range(4)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, HISTORY_FIELD: 0} for k in keys]}))
    for arm in ("new", "ctl"):
        for i, k in enumerate(keys):
            f = tmp_path / arm / f"{i}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_clip(k)))
    argv = ["--manifest", str(manifest), "--counts", f"new={tmp_path / 'new'}", "--counts", f"ctl={tmp_path / 'ctl'}"]
    argv += ["--pair", "new:ctl", "--reps", "10"]
    assert cs.main(argv) == 0
    out = capsys.readouterr()
    appendix = out.out.partition(cs.APPENDIX_LABEL)[2]
    pair_rows = [line for line in appendix.splitlines() if line.startswith("new-vs-ctl")]
    assert pair_rows and all("A: 4 clips, 4 drives, 48 scans" in r and "; B: 4 clips" in r for r in pair_rows)
    assert "has no effect" not in out.err
    assert cs.main([*argv, "--show-below-floor"]) == 0
    assert "--show-below-floor has no effect" in capsys.readouterr().err


def test_a_zero_ceiling_below_the_floor_goes_to_the_appendix() -> None:
    """No real-vs-real match in a subset below the floor: an undefined density headline, the sweep still reported."""
    flat = _counts(
        [{**_clip(k), "ceiling_tp": 0} for k in ("d1_0_1", "d2_0_1")]
    )  # real counts, ceiling matches nothing
    raw = cs.score({"a": flat, "b": flat}, {k: 0 for k in flat.keys}, [("a", "b")], reps=10)  # default floor
    report = raw["arms"]["a"]["all"]
    assert report["density_headline"] is None and report["point_sets"]["overall"]["max_f1"] > 0
    assert raw["pairs"]["a-vs-b"]["all"]["point_sets"]["overall"]["max_f1"]["diff"] == 0.0
    res = cs.move_below_floor_to_appendix(raw)
    headline = res[cs.APPENDIX]["arms"]["a"]["all"]["density_headline"]
    assert headline["value"] is None and headline["floor_ok"] is False
    assert res[cs.APPENDIX]["arms"]["a"]["all"]["point_sets"]["overall"]["max_f1"] > 0
    json.dumps(res, allow_nan=False)
    assert "density-matched headline: n/a (zero ceiling)" in cs.format_table(res)
    with pytest.raises(ValueError, match="ceiling is zero"):  # at the floor it is still an error
        cs.score({"a": flat}, {k: 0 for k in flat.keys}, [], reps=10, floor=NO_FLOOR)


def test_the_command_line_can_only_raise_the_floor(tmp_path: Path) -> None:
    keys = [f"d{i}_0_1" for i in range(2)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, HISTORY_FIELD: 0} for k in keys]}))
    for i, k in enumerate(keys):
        (tmp_path / "a").mkdir(exist_ok=True)
        (tmp_path / "a" / f"{i}.json").write_text(json.dumps(_clip(k)))
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--reps", "5"]
    with pytest.raises(SystemExit):
        cs.main([*argv, "--min-drives", "1"])
    assert cs.main([*argv, "--min-drives", "60"]) == 0


def test_appendix_entries_carry_the_pooled_counters_and_a_grid_edge_cutoff_is_labelled() -> None:
    c = _counts([_clip(f"d{i}_0_1", density=2) for i in range(10)])  # density cut-off 0.5, inside the grid
    top = _counts([_clip(f"d{i}_0_1", density=3) for i in range(10)])  # 0.7: the top of these files' grid
    off_grid = _counts([{**_clip(f"d{i}_0_1"), "density_cutoff": 0.95} for i in range(10)])  # not these files' edge
    floor = Floor(scans=100, real_points=500, clips=10, drives=10)  # the moving set is below it
    res = cs.move_below_floor_to_appendix(
        cs.score({"a": c, "b": c}, {k: 0 for k in c.keys}, [("a", "b")], reps=5, floor=floor)
    )
    entry = res[cs.APPENDIX]["arms"]["a"]["all"]
    assert entry["pooled_counts"]["scans"] == 120 and len(entry["pooled_counts"]["sweep_tp"]) == len(CUTOFFS)
    assert "pooled_counts" not in res["arms"]["a"]["all"]
    pair = res[cs.APPENDIX]["pairs"]["a-vs-b"]["all"]
    assert pair["pooled_counts"]["a"]["real_points"] == 1000 and "pooled_counts" not in res["pairs"]["a-vs-b"]["all"]
    assert res["arms"]["a"]["all"]["density_cutoff_edge"] is None
    edged = cs.score({"t": top}, {k: 0 for k in top.keys}, [], reps=5, floor=NO_FLOOR)
    assert edged["arms"]["t"]["all"]["density_cutoff_edge"].startswith("clamped at the top of the cut-off grid")
    assert "density-matched cut-off of t: clamped at the top" in cs.format_table(cs.move_below_floor_to_appendix(edged))
    inside = cs.score({"o": off_grid}, {k: 0 for k in off_grid.keys}, [], reps=5, floor=NO_FLOOR)
    assert inside["arms"]["o"]["all"]["density_cutoff_edge"] is None  # the edge is the count files' grid, not 0.95

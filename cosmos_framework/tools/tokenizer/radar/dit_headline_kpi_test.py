# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.tools.tokenizer.radar import dit_headline_kpi as hk

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

G = hk.DEFAULT_GATE
NO_FLOOR = hk.Floor(scans=0, real_points=0, clips=0, drives=0)  # test-only: tiny fixtures as results (library/patch)


def _row(
    tp: float, npred: float, ngt: float, ceil_tp: float, scans: float = 12.0, ceiling: str = hk.DEFAULT_CEILING
) -> dict[str, float]:
    """One clip's counters: the ceiling has the same real points as the DiT side and as many previous-scan points."""
    side = hk.CEILING_COUNTERS[ceiling]
    return {
        "all|scans": scans,
        f"all|{G}_dit_tp": tp,
        f"all|{G}_dit_npred": npred,
        f"all|{G}_dit_ngt": ngt,
        f"all|{G}_{side}_tp": ceil_tp,
        f"all|{G}_{side}_npred": ngt,
        f"all|{G}_{side}_ngt": ngt,
    }


def _clips(n_drives: int, per_drive: int, history_of_drive) -> tuple[list[str], dict[str, int]]:
    keys, history = [], {}
    for d in range(n_drives):
        for c in range(per_drive):
            key = f"drive{d:03d}_{c}_{c + 1}"
            keys.append(key)
            history[key] = history_of_drive(d)
    return keys, history


def test_headline_is_pooled_f1_over_pooled_ceiling() -> None:
    rows = {"a_0_1": _row(30, 100, 100, 50), "b_0_1": _row(10, 50, 100, 20)}
    m = hk.headline_metrics(hk.pooled(rows, sorted(rows)), G)
    f1 = 2 * 40 / (150 + 200)
    ceiling = 2 * 70 / (200 + 200)
    assert m["f1"] == pytest.approx(f1)
    assert m["ceiling"] == pytest.approx(ceiling)
    assert m["headline"] == pytest.approx(f1 / ceiling)
    assert m["precision"] == pytest.approx(40 / 150)
    assert m["recall"] == pytest.approx(40 / 200)


def test_each_subset_pools_score_and_ceiling_over_its_own_clips() -> None:
    history = {"x_0_1": 0, "y_0_1": 0, "z_0_1": 3}
    rows = {"x_0_1": _row(10, 100, 100, 40), "y_0_1": _row(20, 100, 100, 40), "z_0_1": _row(80, 100, 100, 90)}
    out = hk.score({"arm": rows}, history, [], floor=hk.Floor(0, 0, 0))["arms"]["arm"]
    assert list(out) == ["no_prefix", "prefix", "all"]
    assert (out["no_prefix"]["clips"], out["prefix"]["clips"], out["all"]["clips"]) == (2, 1, 3)
    assert out["no_prefix"]["f1"] == pytest.approx(30 / 200)
    assert out["no_prefix"]["ceiling"] == pytest.approx(80 / 200)
    assert out["prefix"]["ceiling"] == pytest.approx(0.9)
    assert out["prefix"]["headline"] == pytest.approx(0.8 / 0.9)
    assert out["all"]["headline"] == pytest.approx((110 / 300) / (170 / 300))


def test_a_clip_missing_from_the_manifest_is_an_error() -> None:
    with pytest.raises(KeyError, match="not in the manifest"):
        hk.subset_keys(["known_0_1", "stray_0_1"], {"known_0_1": 0}, "all")


def test_bootstrap_weights_resample_whole_drives_and_are_seeded() -> None:
    keys, _ = _clips(n_drives=5, per_drive=3, history_of_drive=lambda d: 0)
    w = hk.bootstrap_weights(keys, reps=50, seed=7)
    assert w.shape == (50, 15)
    np.testing.assert_array_equal(w, hk.bootstrap_weights(keys, reps=50, seed=7))
    assert not np.array_equal(w, hk.bootstrap_weights(keys, reps=50, seed=8))
    for d in range(5):  # the clips of one drive always carry the same weight
        cols = w[:, 3 * d : 3 * d + 3]
        assert (cols == cols[:, :1]).all()
    np.testing.assert_array_equal(w[:, ::3].sum(1), np.full(50, 5.0))  # each rep draws as many drives as there are


def test_weighted_pooling_equals_resampling_the_clips() -> None:
    rng = np.random.default_rng(3)
    keys, _ = _clips(n_drives=4, per_drive=2, history_of_drive=lambda d: 0)
    rows = {k: _row(*rng.integers(1, 50, 1), 60, 70, 40) for k in keys}
    w = hk.bootstrap_weights(keys, reps=5, seed=1)
    boot = hk.headline_metrics(hk.pooled(rows, keys, w), G)["headline"]
    for rep in range(5):
        expanded = {f"{k}#{i}": rows[k] for k, n in zip(keys, w[rep].astype(int)) for i in range(n)}
        direct = hk.headline_metrics(hk.pooled(expanded, sorted(expanded)), G)["headline"]
        assert boot[rep] == pytest.approx(direct)


def test_identical_arms_have_zero_difference_and_a_better_arm_wins() -> None:
    keys, history = _clips(n_drives=20, per_drive=2, history_of_drive=lambda d: 0 if d % 2 else 1)
    control = {k: _row(30, 100, 100, 60) for k in keys}
    better = {k: _row(45, 100, 100, 60) for k in keys}
    res = hk.score(
        {"new": better, "same": dict(control), "ctl": control},
        history,
        [("new", "ctl"), ("same", "ctl")],
        reps=200,
        floor=hk.Floor(0, 0, 0),
    )["pairs"]
    for subset in ("no_prefix", "prefix", "all"):
        same = res["same-vs-ctl"][subset]["metrics"]["headline"]
        assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]
        assert res["same-vs-ctl"][subset]["verdict"] == "n.s."
        new = res["new-vs-ctl"][subset]
        assert new["metrics"]["headline"]["diff"] == pytest.approx(0.15 / 0.6)
        assert new["metrics"]["headline"]["ci95"][0] > 0 and new["verdict"] == "A higher"
    assert [res["new-vs-ctl"][s]["clips"] for s in ("no_prefix", "prefix", "all")] == [20, 20, 40]


def test_pairs_use_only_clips_both_arms_scored() -> None:
    keys, history = _clips(n_drives=6, per_drive=1, history_of_drive=lambda d: 0)
    a = {k: _row(30, 100, 100, 60) for k in keys}
    b = {k: _row(30, 100, 100, 60) for k in keys[:4]}
    res = hk.score({"a": a, "b": b}, history, [("a", "b")], reps=10, floor=hk.Floor(0, 0, 0))
    assert res["pairs"]["a-vs-b"]["all"]["clips"] == 4
    assert res["arms"]["a"]["all"]["clips"] == 6


def test_a_pair_with_different_scans_on_a_shared_clip_is_an_error() -> None:
    keys, history = _clips(n_drives=3, per_drive=1, history_of_drive=lambda d: 0)
    a = {k: _row(30, 100, 100, 60, scans=12) for k in keys}
    b = {**a, keys[1]: _row(30, 100, 100, 60, scans=6)}
    with pytest.raises(ValueError, match="different numbers of scored scans"):
        hk.score({"a": a, "b": b}, history, [("a", "b")], reps=10, floor=hk.Floor(0, 0, 0))


def test_a_pair_reports_clips_whose_arms_scored_other_real_scans() -> None:
    """Same scan count, other real points (e.g. host vs sensor time base): matched by clip, not by scan, so the pair
    says on how many clips, also in the table."""
    keys, history = _clips(n_drives=3, per_drive=1, history_of_drive=lambda d: 0)
    a = {k: _row(30, 100, 100, 60) for k in keys}
    b = {**a, keys[1]: _row(30, 100, 140, 60)}
    res = hk.score({"a": a, "b": b, "c": a}, history, [("a", "b"), ("a", "c")], reps=10, floor=hk.Floor(0, 0, 0))
    assert res["pairs"]["a-vs-b"]["all"]["clips_with_other_real_scans"] == 1
    assert res["pairs"]["a-vs-c"]["all"]["clips_with_other_real_scans"] == 0
    # same real points, other ceiling counters: also other real scans (the ceiling does not depend on the model)
    d = {**a, keys[2]: {**a[keys[2]], f"all|{G}_lag1v2_tp": 59.0}}
    res_d = hk.score({"a": a, "d": d}, history, [("a", "d")], reps=10, floor=hk.Floor(0, 0, 0, 0))
    assert res_d["pairs"]["a-vs-d"]["all"]["clips_with_other_real_scans"] == 1
    table = hk.format_table(res)
    lines = table.splitlines()
    assert any(line.startswith("a-vs-b") and "other real scans on 1 clips" in line for line in lines)
    assert not any(line.startswith("a-vs-c") and "other real scans" in line for line in lines)


def test_a_zero_ceiling_is_an_error_not_infinity() -> None:
    keys, history = _clips(n_drives=2, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 0) for k in keys}
    with pytest.raises(ValueError, match="ceiling is zero"):
        hk.score({"a": rows}, history, [], floor=hk.Floor(0, 0, 0, 0))
    point = hk.point_metrics(rows, keys, G, allow_zero_ceiling=True)
    assert point["headline"] is None and point["f1"] == pytest.approx(0.3)
    pair = hk.compare(rows, rows, keys, G, reps=10, seed=0, allow_zero_ceiling=True)
    assert pair["headline"] == {"a": None, "b": None, "diff": None, "ci95": None}
    assert pair["f1"] == {"a": pytest.approx(0.3), "b": pytest.approx(0.3), "diff": 0.0, "ci95": [0.0, 0.0]}


def test_floor_is_checked_per_subset_and_per_arm() -> None:
    keys, history = _clips(n_drives=3, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 60, scans=12) for k in keys}
    floor = hk.Floor(scans=36, real_points=300, clips=3, drives=3)
    out = hk.score({"a": rows, "b": rows}, history, [("a", "b")], reps=10, floor=floor)
    assert out["arms"]["a"]["all"]["floor_ok"] is True
    assert (out["arms"]["a"]["all"]["scans"], out["arms"]["a"]["all"]["real_points"]) == (36, 300)
    assert out["arms"]["a"]["prefix"]["floor_ok"] is False and out["arms"]["a"]["prefix"]["clips"] == 0
    assert out["pairs"]["a-vs-b"]["prefix"]["floor_ok"] is False and "metrics" not in out["pairs"]["a-vs-b"]["prefix"]
    tight = hk.score({"a": rows}, history, [], floor=hk.Floor(scans=37, real_points=0, clips=0, drives=0))
    assert tight["arms"]["a"]["all"]["floor_ok"] is False


def test_many_clips_of_few_drives_are_below_the_floor() -> None:
    """The CI resamples drives: 60 clips of one drive pass the scan, point and clip floors but not the drive floor."""
    keys, history = _clips(n_drives=1, per_drive=60, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 2000, 2000, 1000, scans=20) for k in keys}
    out = hk.score({"a": rows, "b": rows}, history, [("a", "b")], reps=10)
    size = out["arms"]["a"]["all"]
    assert (size["clips"], size["drives"], size["scans"], size["real_points"]) == (60, 1, 1200, 120_000)
    assert size["floor_ok"] is False and out["pairs"]["a-vs-b"]["all"]["floor_ok"] is False
    assert hk.score({"a": rows}, history, [], floor=hk.Floor(drives=1))["arms"]["a"]["all"]["floor_ok"] is True


DENSITY = {
    "mode": "density",
    "tau": 0.214,
    "rule": "density-matched tau*",
    "calibration_set": "c",
    "calibration_clips": 64,
}


def _write_counts(root: Path, rows: dict[str, dict[str, float]], cutoff: dict | None = DENSITY) -> None:
    """Count files as ``dit_headline_counts`` writes them: by default at a density-matched cut-off."""
    for i, (key, row) in enumerate(rows.items()):
        path = root / f"part{i % 2}" / f"{i:03d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if cutoff is None else {"cutoff": cutoff}
        path.write_text(json.dumps({"key": key, **row, "all|other_counter": 1.0, **extra}))


def test_load_counts_reads_nested_files_and_rejects_bad_input(tmp_path: Path) -> None:
    rows = {"d1_0_1": _row(1, 2, 3, 1), "d2_0_1": _row(2, 3, 4, 2)}
    _write_counts(tmp_path / "ok", rows)
    assert hk.load_counts(tmp_path / "ok", G) == rows  # counters of other gates / metrics are ignored
    with pytest.raises(ValueError, match="missing counters"):
        hk.load_counts(tmp_path / "ok", "other")
    _write_counts(tmp_path / "dup", rows)
    (tmp_path / "dup" / "extra.json").write_text(json.dumps({"key": "d1_0_1", **rows["d1_0_1"]}))
    with pytest.raises(ValueError, match="appears twice"):
        hk.load_counts(tmp_path / "dup", G)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no count files"):
        hk.load_counts(tmp_path / "empty", G)
    other = {"d1_0_1": {**rows["d1_0_1"], f"all|{G}_lag1v2_ngt": 4.0}}  # ceiling scored other real scans
    _write_counts(tmp_path / "mismatch", other)
    with pytest.raises(ValueError, match="same scored real scans"):
        hk.load_counts(tmp_path / "mismatch", G)


def test_cli_writes_subsets_in_order_and_flags_the_floor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys, history = _clips(n_drives=8, per_drive=1, history_of_drive=lambda d: 0 if d < 5 else 2)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "ctl", {k: _row(30, 100, 100, 60) for k in keys})
    _write_counts(tmp_path / "new", {k: _row(40 + i, 100, 100, 60) for i, k in enumerate(keys)})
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
        "100",
        "--out",
        str(out),
    ]
    assert hk.main(argv) == 0
    res = json.loads(out.read_text())
    assert res["meta"]["primary_subset"] == "no_prefix"
    assert res["meta"]["bootstrap"]["reps"] == 100
    assert list(res["pairs"]["new-vs-ctl"]) == ["no_prefix", "prefix", "all"]
    assert [res["pairs"]["new-vs-ctl"][s]["clips"] for s in ("no_prefix", "prefix", "all")] == [5, 3, 8]
    text = capsys.readouterr().out
    lines = [line for line in text.splitlines() if line.startswith("new-vs-ctl")]
    assert ["No radar history" in lines[0], "With radar history" in lines[1], "All clips" in lines[2]] == [True] * 3
    assert "BELOW FLOOR" in text  # 8 clips are far below the default floor
    assert hk.main([*argv, "--fail-below-floor"]) == 2
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)  # test-only: the command line itself cannot lower the floor
    assert hk.main([*argv, "--fail-below-floor"]) == 0


def test_the_ceiling_definition_selects_its_counters(tmp_path: Path) -> None:
    """ceiling_v2 is the default; ceiling_v1 reads the old counters, so published numbers stay reproducible."""
    assert hk.DEFAULT_CEILING == "ceiling_v2"
    assert hk.CEILING_COUNTERS == {"ceiling_v1": "lag1", "ceiling_v2": "lag1v2"}
    rows = {k: {**_row(30, 100, 100, 50, ceiling="ceiling_v1"), **_row(30, 100, 100, 80)} for k in ("d1_0_1", "d2_0_1")}
    _write_counts(tmp_path / "both", rows)
    v1 = hk.point_metrics(hk.load_counts(tmp_path / "both", G, "ceiling_v1"), sorted(rows), G, "ceiling_v1")
    v2 = hk.point_metrics(hk.load_counts(tmp_path / "both", G), sorted(rows), G)
    assert v1["f1"] == v2["f1"] == pytest.approx(0.3)
    assert (v1["ceiling"], v2["ceiling"]) == (pytest.approx(0.5), pytest.approx(0.8))
    assert v1["headline"] == pytest.approx(0.6) and v2["headline"] == pytest.approx(0.375)
    _write_counts(tmp_path / "old", {k: _row(30, 100, 100, 50, ceiling="ceiling_v1") for k in rows})
    with pytest.raises(ValueError, match="ceiling 'ceiling_v2'"):
        hk.load_counts(tmp_path / "old", G)  # old count files without the new ceiling: a clear error, not a fallback


def test_cli_records_the_ceiling_definition(tmp_path: Path) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 50, ceiling="ceiling_v1") for k in keys})
    out = tmp_path / "out.json"
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--out", str(out)]
    assert hk.main([*argv, "--ceiling", "ceiling_v1"]) == 0
    res = json.loads(out.read_text())
    ceiling = res[hk.APPENDIX]["arms"]["a"]["all"]["ceiling"]  # 4 drives: below the floor, so in the appendix
    assert res["meta"]["ceiling"] == "ceiling_v1" and ceiling == pytest.approx(0.5)
    with pytest.raises(SystemExit):
        hk.main([*argv, "--ceiling", "ceiling_v3"])


def test_gate_label_comes_from_the_same_read_as_the_counts_and_the_library_refuses_mixed_gates(tmp_path: Path) -> None:
    """``load_counts_and_gate`` returns the counts and the gate of one read pass (no second read of the directory to
    disagree with it); ``score`` and the loader refuse mixed gates at the library level, not only the CLI."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys}
    _write_counts(tmp_path / "old", rows)
    _write_counts(tmp_path / "new", rows)
    for f in (tmp_path / "new").rglob("*.json"):
        f.write_text(json.dumps({**json.loads(f.read_text()), "doppler_gate_velocity": "sensor"}))
    old, old_gate = hk.load_counts_and_gate(tmp_path / "old", G)
    new, new_gate = hk.load_counts_and_gate(tmp_path / "new", G)
    assert (old_gate, new_gate) == ("ego_speed", "sensor") and old == new == hk.load_counts(tmp_path / "old", G)
    with pytest.raises(hk.MixedDopplerGateError, match="different Doppler gates"):
        hk.score({"a": new, "b": old}, history, [("a", "b")], gate=G, doppler_gates={"a": new_gate, "b": old_gate})
    hk.score({"a": new, "b": new}, history, [("a", "b")], gate=G, doppler_gates={"a": new_gate, "b": new_gate})
    # the files of one arm disagreeing is refused by the same read
    first = sorted((tmp_path / "new").rglob("*.json"))[0]
    first.write_text(json.dumps({**json.loads(first.read_text()), "doppler_gate_velocity": "ego_speed"}))
    with pytest.raises(hk.MixedDopplerGateError, match="different Doppler gates"):
        hk.load_counts_and_gate(tmp_path / "new", G)


def test_python_callers_cannot_compare_arms_with_different_or_unchecked_doppler_gates(tmp_path: Path) -> None:
    """The label travels with the counts (``load_counts``), so ``score(load_counts(...))`` refuses mixed gates without a
    ``doppler_gates`` map; a map must name every arm; a labelled arm beside an unlabelled one cannot be checked."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys}
    for name in ("old", "new"):
        _write_counts(tmp_path / name, rows)
    for f in (tmp_path / "new").rglob("*.json"):
        f.write_text(json.dumps({**json.loads(f.read_text()), "doppler_gate_velocity": "sensor"}))
    old, new = hk.load_counts(tmp_path / "old", G), hk.load_counts(tmp_path / "new", G)
    assert (old.doppler_gate, new.doppler_gate) == ("ego_speed", "sensor")
    floor = hk.Floor(0, 0, 0, 0)
    with pytest.raises(hk.MixedDopplerGateError, match="different Doppler gates"):
        hk.score({"a": new, "b": old}, history, [("a", "b")], gate=G, floor=floor)
    # the same gate on both: scored
    hk.score({"a": new, "b": hk.load_counts(tmp_path / "new", G)}, history, [("a", "b")], gate=G, reps=10, floor=floor)
    # a map cannot relabel an arm whose counts record another gate (the ego-speed arm called 'sensor')
    with pytest.raises(hk.MixedDopplerGateError, match="cannot override the recorded label"):
        hk.score(
            {"a": old, "b": new},
            history,
            [("a", "b")],
            gate=G,
            floor=floor,
            doppler_gates={"a": "sensor", "b": "sensor"},
        )
    # a map fills in the label of plain counts
    hk.score(
        {"a": dict(old), "b": dict(new)},
        history,
        [("a", "b")],
        gate=G,
        reps=10,
        floor=floor,
        doppler_gates={"a": "sensor", "b": "sensor"},
    )
    # a map naming only one of the compared arms is refused, not waved through
    with pytest.raises(ValueError, match="label every arm"):
        hk.score({"a": old, "b": new}, history, [("a", "b")], gate=G, floor=floor, doppler_gates={"a": "ego_speed"})
    # a labelled arm paired with plain (unlabelled) counts cannot be checked
    with pytest.raises(ValueError, match="carry no Doppler gate label"):
        hk.score({"a": new, "b": dict(old)}, history, [("a", "b")], gate=G, floor=floor)
    # hand-built counts that no arm labels are scored as before
    hk.score({"a": dict(old), "b": dict(old)}, history, [("a", "b")], gate=G, reps=10, floor=floor)


def test_compare_from_python_refuses_counts_labelled_with_different_doppler_gates(tmp_path: Path) -> None:
    """``compare`` (not only ``score`` and the CLI) enforces the Doppler-gate label of the counts it is given."""
    keys, _ = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys}
    for name in ("old", "new"):
        _write_counts(tmp_path / name, rows)
    for f in (tmp_path / "new").rglob("*.json"):
        f.write_text(json.dumps({**json.loads(f.read_text()), "doppler_gate_velocity": "sensor"}))
    old, new = hk.load_counts(tmp_path / "old", G), hk.load_counts(tmp_path / "new", G)
    with pytest.raises(hk.MixedDopplerGateError, match="different Doppler gates"):
        hk.compare(new, old, keys, G, 10, 0)
    hk.compare(new, hk.load_counts(tmp_path / "new", G), keys, G, 10, 0)  # same gate: a pair
    with pytest.raises(ValueError, match="carries a Doppler gate label"):
        hk.compare(new, dict(old), keys, G, 10, 0)  # a labelled side beside an unlabelled one cannot be checked
    hk.compare(dict(old), dict(new), keys, G, 10, 0)  # hand-built counts carry no label: compared as before


def test_cli_refuses_arms_scored_with_different_doppler_gates(tmp_path: Path) -> None:
    """Count files without the field were scored with the ego speed along the boresight; an arm scored with the sensor
    velocity cannot be paired with them (nor its own files mixed), and the result records the gate it used."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    rows = {k: _row(30, 100, 100, 50) for k in keys}
    _write_counts(tmp_path / "old", rows)
    _write_counts(tmp_path / "new", rows)
    for f in (tmp_path / "new").rglob("*.json"):
        f.write_text(json.dumps({**json.loads(f.read_text()), "doppler_gate_velocity": "sensor"}))
    out = tmp_path / "out.json"
    base = ["--manifest", str(manifest), "--out", str(out)]
    assert hk.main([*base, "--counts", f"a={tmp_path / 'new'}"]) == 0
    assert json.loads(out.read_text())["meta"]["doppler_gate_velocity"] == "sensor"
    assert hk.main([*base, "--counts", f"a={tmp_path / 'old'}"]) == 0
    assert json.loads(out.read_text())["meta"]["doppler_gate_velocity"] == "ego_speed"
    with pytest.raises(SystemExit):
        hk.main([*base, "--counts", f"a={tmp_path / 'new'}", "--counts", f"b={tmp_path / 'old'}", "--pair", "a:b"])


def _write_arm(root: Path, rows: dict[str, dict[str, float]], entries: dict[str, str] | None, gate: str) -> None:
    """Count files of one arm: Doppler gate ``gate`` and, when given, the motion cache entry hash of each clip."""
    _write_counts(root, rows)
    for f in root.rglob("*.json"):
        data = json.loads(f.read_text())
        data["doppler_gate_velocity"] = gate
        if entries is not None:
            data["motion_entry"] = {"id": "e" + entries[data["key"]][:8], "sha256": entries[data["key"]]}
        f.write_text(json.dumps(data))


def test_differing_motion_cache_entries_warn_side_by_side_and_paired_in_sensor_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys}
    same = {k: f"{i:064x}" for i, k in enumerate(keys)}
    other = {**same, keys[1]: "f" * 64, keys[3]: "e" * 64}  # arm b used different entries on two clips
    _write_arm(tmp_path / "a", rows, same, "sensor")
    _write_arm(tmp_path / "b", rows, other, "sensor")
    _write_arm(tmp_path / "c", rows, same, "sensor")
    arms = {name: hk.load_counts(tmp_path / name, G) for name in "abc"}
    floor = hk.Floor(0, 0, 0, 0)
    # side by side (no pair): the warning is in the result and in the printed table
    side = hk.score(arms, history, [], gate=G, reps=10, floor=floor)
    check = side["motion_entry_check"]["side_by_side"]
    assert sorted(check["mismatched"]) == sorted([keys[1], keys[3]]) and check["shared_clips"] == len(keys)
    assert set(check["mismatched"][keys[1]]) == {"a", "b", "c"}
    text = hk.format_table(side)
    assert "WARNING: side by side" in text and keys[1] in text and "2 of 4 shared clips" in text
    # paired: a pair that includes b lists them, the clean pair a:c does not
    paired = hk.score(arms, history, [("a", "b"), ("a", "c")], gate=G, reps=10, floor=floor)
    pairs = paired["motion_entry_check"]["pairs"]
    assert len(pairs["a-vs-b"]["mismatched"]) == 2 and pairs["a-vs-c"]["mismatched"] == {}
    paired_text = hk.format_table(paired)
    assert "WARNING: pair a-vs-b" in paired_text and "WARNING: pair a-vs-c" not in paired_text
    # the CLI prints it and still scores (no refusal)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    out = tmp_path / "out.json"
    argv = [
        "--manifest",
        str(manifest),
        "--out",
        str(out),
        "--counts",
        f"a={tmp_path / 'a'}",
        "--counts",
        f"b={tmp_path / 'b'}",
    ]
    assert hk.main([*argv, "--pair", "a:b"]) == 0
    printed = capsys.readouterr().out
    assert "WARNING: side by side" in printed and "WARNING: pair a-vs-b" in printed
    assert "motion_entry_check" in json.loads(out.read_text())
    # the same entries everywhere: no warning
    clean = hk.score({"a": arms["a"], "c": arms["c"]}, history, [("a", "c")], gate=G, reps=10, floor=floor)
    assert "WARNING" not in hk.format_table(clean)


def test_an_arm_without_a_recorded_entry_is_flagged_but_never_refused(tmp_path: Path) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys}
    entries = {k: f"{i:064x}" for i, k in enumerate(keys)}
    _write_arm(tmp_path / "new", rows, entries, "sensor")
    _write_arm(tmp_path / "old", rows, None, "sensor")  # scored before the entry was recorded
    _write_arm(tmp_path / "old2", rows, None, "sensor")
    floor = hk.Floor(0, 0, 0, 0)
    arms = {n: hk.load_counts(tmp_path / n, G) for n in ("new", "old", "old2")}
    mixed = hk.score({n: arms[n] for n in ("new", "old")}, history, [("new", "old")], gate=G, reps=10, floor=floor)
    assert len(mixed["motion_entry_check"]["side_by_side"]["mismatched"]) == len(keys)
    assert "WARNING: pair new-vs-old" in hk.format_table(mixed)
    neither = hk.score({n: arms[n] for n in ("old", "old2")}, history, [("old", "old2")], gate=G, reps=10, floor=floor)
    assert "cannot be verified" in hk.format_table(neither)


def test_ego_speed_ceiling_v1_comparisons_are_not_checked_for_motion_entries(tmp_path: Path) -> None:
    """Count files that do not read the fitted motion (ceiling_v1, ego-speed gate) compare exactly as before, even when
    their entries (if any) differ or are absent."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50, ceiling="ceiling_v1") for k in keys}
    _write_arm(tmp_path / "a", rows, None, "ego_speed")
    _write_arm(tmp_path / "b", rows, {k: f"{i:064x}" for i, k in enumerate(keys)}, "ego_speed")
    arms = {n: hk.load_counts(tmp_path / n, G, "ceiling_v1") for n in "ab"}
    result = hk.score(arms, history, [("a", "b")], gate=G, ceiling="ceiling_v1", reps=10, floor=hk.Floor(0, 0, 0, 0))
    assert "motion_entry_check" not in result and "WARNING" not in hk.format_table(result)


def test_fail_below_floor_covers_single_arm_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 50) for k in keys})
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--fail-below-floor"]
    assert hk.main(argv) == 2  # no pairs, but the arm itself is far below the default floor
    main_table, _, appendix = capsys.readouterr().out.partition(hk.APPENDIX_LABEL)
    assert "0.6000" not in main_table  # below the floor the arm's headline (F1 0.3 / ceiling 0.5) is not a result
    assert "0.6000" in appendix  # but it is listed in the appendix, without pairs too
    assert hk.main([*argv, "--show-below-floor"]) == 2  # the old flag is still accepted
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", hk.Floor(scans=0, real_points=0, clips=0))  # test-only floor
    assert hk.main(argv) == 2  # 4 drives, below the 50-drive floor
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)
    assert hk.main(argv) == 0


def _with_persistent(row: dict[str, float], dit: tuple, ceiling: tuple, ngt_p: float) -> dict[str, float]:
    """Add the optional persistent-point counters: ``dit`` / ``ceiling`` = (npred, tp_p, tp_np)."""
    out = dict(row)
    for side, (npred, tp_p, tp_np) in (("dit", dit), ("lag1v2", ceiling)):
        values = {"scans": row["all|scans"], "ngt": row[f"all|{G}_dit_ngt"], "ngt_p": ngt_p, "npred": npred,
                  "tp_p": tp_p, "tp_np": tp_np}  # fmt: skip
        out.update({f"all|{G}_{side}_pers_{k}": float(v) for k, v in values.items()})
    return out


def test_persistent_points_are_an_optional_secondary_read_that_leaves_the_headline_alone(tmp_path: Path) -> None:
    keys, history = _clips(n_drives=4, per_drive=2, history_of_drive=lambda d: 0)
    plain = {k: _row(30, 100, 100, 60) for k in keys}
    extra = {k: _with_persistent(plain[k], dit=(100, 20, 10), ceiling=(100, 45, 15), ngt_p=60) for k in keys}
    out_plain = hk.score({"m": plain}, history, [], floor=hk.Floor(0, 0, 0, 0))["arms"]["m"]["all"]
    out = hk.score({"m": extra}, history, [], floor=hk.Floor(0, 0, 0, 0))["arms"]["m"]["all"]
    for name in hk.METRICS:
        assert out[name] == out_plain[name]  # the headline does not move
    assert not any(m in out_plain for m in hk.SECONDARY_METRICS)
    # model: recall 20/60, precision_dc 20/(100-10); ceiling: 45/60, 45/(100-15)
    r, p = 20 / 60, 20 / 90
    rc, pc = 45 / 60, 45 / 85
    assert out["persistent_recall"] == pytest.approx(r / rc)
    assert out["persistent_f1"] == pytest.approx((2 * r * p / (r + p)) / (2 * rc * pc / (rc + pc)))
    assert out["persistent_share"] == pytest.approx(0.6)
    better = {k: _with_persistent(plain[k], dit=(100, 30, 10), ceiling=(100, 45, 15), ngt_p=60) for k in keys}
    pair = hk.score({"a": better, "b": extra}, history, [("a", "b")], reps=50, floor=hk.Floor(0, 0, 0, 0))
    m = pair["pairs"]["a-vs-b"]["all"]["metrics"]
    assert m["persistent_recall"]["diff"] > 0 and m["persistent_recall"]["ci95"][0] > 0
    assert m["headline"]["diff"] == 0.0
    no_pers = hk.score({"a": better, "b": plain}, history, [("a", "b")], reps=10, floor=hk.Floor(0, 0, 0, 0))
    assert "persistent_recall" not in no_pers["pairs"]["a-vs-b"]["all"]["metrics"]  # only when both arms have it


def test_persistent_counters_must_be_complete_and_cover_every_clip(tmp_path: Path) -> None:
    keys, _ = _clips(n_drives=2, per_drive=1, history_of_drive=lambda d: 0)
    full = {
        k: _with_persistent(_row(30, 100, 100, 60), dit=(100, 20, 10), ceiling=(100, 45, 15), ngt_p=60) for k in keys
    }
    partial = {k: dict(v) for k, v in full.items()}
    del partial[keys[0]][f"all|{G}_dit_pers_tp_np"]
    _write_counts(tmp_path / "partial", partial)
    with pytest.raises(ValueError, match="some but not all persistent"):
        hk.load_counts(tmp_path / "partial", G)
    mixed = {keys[0]: full[keys[0]], keys[1]: _row(30, 100, 100, 60)}
    _write_counts(tmp_path / "mixed", mixed)
    rows = hk.load_counts(tmp_path / "mixed", G)
    assert all(not any("_pers_" in n for n in r) for r in rows.values())  # dropped, never mixed clip sets
    _write_counts(tmp_path / "full", full)
    assert hk.load_counts(tmp_path / "full", G) == full
    assert not hk.persistent_counter_names(G, hk.CEILING_V1)  # ceiling_v1 has no persistent read


def test_an_undefined_persistent_read_does_not_stop_the_headline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys, history = _clips(n_drives=4, per_drive=2, history_of_drive=lambda d: 0)
    # The ceiling matches real points, but none of them persistent: persistent recall / F1 have no ceiling to divide by.
    a = {k: _with_persistent(_row(40, 100, 100, 60), dit=(100, 20, 10), ceiling=(100, 0, 15), ngt_p=60) for k in keys}
    b = {k: _with_persistent(_row(30, 100, 100, 60), dit=(100, 10, 10), ceiling=(100, 0, 15), ngt_p=60) for k in keys}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", a)
    _write_counts(tmp_path / "b", b)
    out = tmp_path / "out.json"
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--counts", f"b={tmp_path / 'b'}"]
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)  # test-only floor
    assert hk.main([*argv, "--pair", "a:b", "--reps", "20", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    arm = res["arms"]["a"]["all"]
    assert arm["headline"] == pytest.approx(0.4 / 0.6)  # the headline is reported as before
    assert arm["persistent_recall"] is None and arm["persistent_f1"] is None
    assert arm["persistent_share"] == pytest.approx(0.6)  # still defined: it does not use the ceiling
    m = res["pairs"]["a-vs-b"]["all"]["metrics"]
    assert m["persistent_recall"] == {"a": None, "b": None, "diff": None, "ci95": None}
    assert m["persistent_share"]["diff"] == 0.0 and m["headline"]["diff"] > 0
    assert "n/a" in capsys.readouterr().out


def test_a_persistent_read_without_a_scan_but_with_points_is_refused(tmp_path: Path) -> None:
    """Such counters would add persistent clips, drives and points to the persistent read's own floor."""
    keys, _ = _clips(n_drives=1, per_drive=1, history_of_drive=lambda d: 0)
    good = _with_persistent(_row(30, 100, 100, 60), dit=(100, 20, 10), ceiling=(100, 45, 15), ngt_p=60)
    bad = {**good, f"all|{G}_dit_pers_scans": 0.0, f"all|{G}_lag1v2_pers_scans": 0.0}
    _write_counts(tmp_path / "bad", {keys[0]: bad})
    with pytest.raises(ValueError, match="impossible counts") as err:
        hk.load_counts(tmp_path / "bad", G)
    assert keys[0] in str(err.value) and str(tmp_path / "bad") in str(err.value)
    assert "no persistent-read scan, but nonzero persistent counters" in str(err.value)
    empty = {**bad, **{n: 0.0 for n in bad if "_pers_" in n}}  # a read with no scan and no counts is consistent
    _write_counts(tmp_path / "empty", {keys[0]: empty})
    assert hk.load_counts(tmp_path / "empty", G)[keys[0]] == empty


def test_a_refusal_lists_the_first_few_counters_only() -> None:
    row = {"all|scans": 0.0, **{f"all|c{i}": 1.0 for i in range(10)}}
    (message,) = hk.count_errors(row, G)
    assert message == "no scored scan, but nonzero counters: all|c0 = 1, all|c1 = 1, all|c2 = 1, all|c3 = 1 and 6 more"


def test_empty_records_neither_pair_nor_join_the_bootstrap() -> None:
    """An all-zero record in one arm does not pair with the other arm's scored clip (no scan-count error), and empty
    records on drives of their own leave the pair's interval exactly as without them."""
    keys, history = _clips(n_drives=6, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30 + 5 * i, 100, 100, 50 + i) for i, k in enumerate(keys)}
    empty = _row(0, 0, 0, 0, scans=0)
    placeholder = {**rows, keys[0]: empty}  # arm b has a placeholder where arm a scored the clip
    res = hk.score({"a": rows, "b": placeholder}, history, [("a", "b")], reps=50, floor=NO_FLOOR)
    pair = res["pairs"]["a-vs-b"]["all"]
    assert (pair["clips"], pair["clips_only_in_a"], pair["clips_only_in_b"]) == (5, 1, 0)
    note = "(paired on 5 shared scored clips; 1 only in A, 0 only in B)"
    assert note in next(
        line for line in hk.format_table(res).splitlines() if line.startswith("a-vs-b") and "All" in line
    )
    # the note also stands beside a pair withheld to the appendix (its main row and its appendix row) ...
    high = hk.Floor(scans=0, real_points=0, clips=50, drives=50)
    withheld = hk.withhold_below_floor(
        hk.score({"a": rows, "b": placeholder}, history, [("a", "b")], reps=50, floor=high)
    )
    pair_rows = [line for line in hk.format_table(withheld).splitlines() if line.startswith("a-vs-b") and "All" in line]
    assert len(pair_rows) == 2 and all(note in line for line in pair_rows)
    # ... and beside a pair with no shared scored clip
    disjoint = {k: (empty if i < 3 else rows[k]) for i, k in enumerate(keys)}
    complement = {k: (rows[k] if i < 3 else empty) for i, k in enumerate(keys)}
    none_shared = hk.score({"a": disjoint, "b": complement}, history, [("a", "b")], reps=50, floor=NO_FLOOR)
    row = next(
        line for line in hk.format_table(none_shared).splitlines() if line.startswith("a-vs-b") and "All" in line
    )
    assert "(no shared clips)  (paired on 0 shared scored clips; 3 only in A, 3 only in B)" in row
    extra = {f"drive9{i:02d}_0_1": 0 for i in range(6)}  # empty records on 6 more drives, in both arms
    other = {k: _row(20 + 9 * (i % 3), 100, 100, 50 + i) for i, k in enumerate(keys)}  # arm b differs per clip
    padded_a, padded_b = ({**r, **dict.fromkeys(extra, empty)} for r in (rows, other))
    base = hk.score({"a": rows, "b": other}, history, [("a", "b")], reps=50, floor=NO_FLOOR)
    more = hk.score({"a": padded_a, "b": padded_b}, {**history, **extra}, [("a", "b")], reps=50, floor=NO_FLOOR)
    assert (
        base["pairs"]["a-vs-b"]["all"]["metrics"]["headline"]["ci95"][0]
        != base["pairs"]["a-vs-b"]["all"]["metrics"]["headline"]["ci95"][1]
    )
    assert more["pairs"]["a-vs-b"]["all"]["metrics"] == base["pairs"]["a-vs-b"]["all"]["metrics"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [({"all|scans": None}, "not numbers: all|scans = None"), ({f"all|{G}_dit_tp": "30"}, "not numbers"),
     ({f"all|{G}_lag1v2_ngt": 90.0}, "real points on the model side"),
     ({"all|scans": "drop"}, "missing counters \\['all\\|scans'\\] \\(counts not computed for gate 'v' and ceiling 'ceiling_v2'\\)$")],
)  # fmt: skip
def test_count_record_names_the_problem(change: dict, reason: str) -> None:
    good = _row(30, 100, 100, 60)
    assert hk.count_record(good, G) == good
    bad = {name: value for name, value in {**good, **change}.items() if value != "drop"}
    with pytest.raises(ValueError, match=reason):
        hk.count_record(bad, G)


def test_the_default_gate_is_gate_v2_and_gate_v1_stays_readable_by_name() -> None:
    """Gate v2 (sn_snrrange_sd, prefix v) is the default; gate v1 (sn_osnr_sd, prefix s) is still read by its prefix."""
    assert (hk.DEFAULT_GATE, hk.GATE_METRICS[hk.DEFAULT_GATE]) == ("v", "sn_snrrange_sd")
    assert hk.GATE_METRICS["s"] == "sn_osnr_sd"
    v1 = {name.replace(f"all|{G}_", "all|s_"): value for name, value in _row(30, 100, 100, 60).items()}
    assert hk.count_record(v1, "s") == v1
    m = hk.headline_metrics(v1, "s")
    assert m["f1"] == pytest.approx(60 / 200) and m["ceiling"] == pytest.approx(0.6)
    # a gate v1 file read at the default gate is refused, and the message names the gate that is there
    with pytest.raises(ValueError, match="prefix 's' = sn_osnr_sd is there: re-count with the gate, or pass --gate s"):
        hk.count_record(v1, G)


def test_a_count_file_counted_with_another_gate_is_refused() -> None:
    row = _row(30, 100, 100, 60)
    assert hk.count_record({**row, hk.GATE_METRIC_FIELD: "sn_snrrange_sd"}, G)
    with pytest.raises(ValueError, match="counted with the gate 'sn_osnr_sd', not 'sn_snrrange_sd'"):
        hk.count_record({**row, hk.GATE_METRIC_FIELD: "sn_osnr_sd"}, G)


def test_the_headline_json_names_its_gate(tmp_path: Path) -> None:
    keys, history = _clips(n_drives=2, per_drive=1, history_of_drive=lambda d: 0)
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 50) for k in keys})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"entries": [{"key": k, "camera_condition_latents": h} for k, h in history.items()]})
    )
    out = tmp_path / "headline.json"
    hk.main(["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--reps", "10", "--out", str(out)])
    meta = json.loads(out.read_text())["meta"]
    assert (meta["gate"], meta["gate_metric"]) == ("v", "sn_snrrange_sd")


def test_counters_must_be_whole_counts(tmp_path: Path) -> None:
    keys, _ = _clips(n_drives=1, per_drive=1, history_of_drive=lambda d: 0)
    _write_counts(tmp_path / "bad", {keys[0]: {**_row(0, 0, 0, 0, scans=0), "all|scans": 1e-9}})
    with pytest.raises(ValueError, match="not whole non-negative counts: all\\|scans = 1e-09"):
        hk.load_counts(tmp_path / "bad", G)


def test_the_persistent_table_shows_the_reads_own_clips() -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {}
    for i, k in enumerate(keys):
        ngt_p = 60 if i < 2 else 0  # persistent points on 2 of the 4 clips
        rows[k] = _with_persistent(
            _row(30, 100, 100, 50), dit=(100, min(20, ngt_p), 10), ceiling=(100, min(45, ngt_p), 15), ngt_p=ngt_p
        )
    text = hk.format_table(hk.score({"a": rows}, history, [], reps=10, floor=NO_FLOOR))
    section = text.split("secondary: persistent points")[1]
    row = next(line for line in section.splitlines() if line.startswith("a ") and "All clips" in line)
    assert re.search(r"All clips\s+2\s", row)  # 2 clips hold persistent points, not the headline's 4


def test_a_record_without_a_scored_scan_but_with_points_is_refused(tmp_path: Path) -> None:
    """Such a record would add real points to the floor and the headline while counting as no clip."""
    keys, _ = _clips(n_drives=1, per_drive=1, history_of_drive=lambda d: 0)
    _write_counts(tmp_path / "bad", {keys[0]: _row(0, 0, 100000, 0, scans=0)})
    with pytest.raises(ValueError, match="impossible counts") as err:
        hk.load_counts(tmp_path / "bad", G)
    assert keys[0] in str(err.value) and "no scored scan, but nonzero counters" in str(err.value)
    assert str(tmp_path / "bad") in str(err.value)  # names the file
    _write_counts(tmp_path / "empty", {keys[0]: _row(0, 0, 0, 0, scans=0)})  # an all-zero record is consistent
    assert hk.load_counts(tmp_path / "empty", G)[keys[0]]["all|scans"] == 0


@pytest.mark.parametrize(
    "change, reason",
    [
        ({f"all|{G}_dit_tp": 200.0}, "200 matches for 100 generated"),  # F1 and recall of 2 otherwise
        ({f"all|{G}_lag1v2_tp": 101.0}, "lag1v2: 101 matches"),
        ({f"all|{G}_dit_npred": -1.0}, "= -1"),
        ({"all|scans": float("nan")}, "all|scans = nan"),
        (
            {f"all|{G}_dit_pers_tp_p": 61.0},
            "dit: persistent counters",
        ),  # more persistent matches than persistent points
        ({f"all|{G}_lag1v2_pers_tp_np": 90.0}, "lag1v2: persistent counters"),  # 45 + 90 matches for 100 points
        # the persistent read scores a subset of the headline's scans and real points, the same on both sides
        ({f"all|{G}_dit_pers_scans": 13.0, f"all|{G}_lag1v2_pers_scans": 13.0}, "13 persistent-read scans for 12"),
        ({f"all|{G}_dit_pers_ngt": 150.0, f"all|{G}_lag1v2_pers_ngt": 150.0}, "150 persistent-read real points"),
        ({f"all|{G}_lag1v2_pers_ngt_p": 50.0}, "persistent ngt_p differs between the model (60) and the ceiling (50)"),
    ],
)
def test_impossible_counts_are_refused(tmp_path: Path, change: dict[str, float], reason: str) -> None:
    keys, _ = _clips(n_drives=1, per_drive=1, history_of_drive=lambda d: 0)
    good = _with_persistent(_row(30, 100, 100, 60), dit=(100, 20, 10), ceiling=(100, 45, 15), ngt_p=60)
    _write_counts(tmp_path / "good", {keys[0]: good})
    assert hk.load_counts(tmp_path / "good", G)[keys[0]] == good
    _write_counts(tmp_path / "bad", {keys[0]: {**good, **change}})
    with pytest.raises(ValueError, match="impossible counts") as err:
        hk.load_counts(tmp_path / "bad", G)
    assert reason in str(err.value)


def test_below_floor_numbers_go_to_the_appendix_not_the_main_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Below the display floor the main blocks have no headline, CI or verdict; the appendix lists them."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "ctl", {k: _row(30, 100, 100, 50) for k in keys})
    _write_counts(tmp_path / "new", {k: _row(35, 100, 100, 50) for k in keys})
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
        "50",
        "--out",
        str(out),
    ]
    assert hk.main(argv) == 0  # --fail-below-floor still decides the exit code
    res = json.loads(out.read_text())
    arm, pair = res["arms"]["new"]["no_prefix"], res["pairs"]["new-vs-ctl"]["no_prefix"]
    assert "appendix_below_floor" in res["meta"]["below_floor"]
    assert arm["floor_ok"] is False and arm["headline"] is None
    assert (arm["clips"], arm["drives"], arm["scans"], arm["real_points"]) == (4, 4, 48, 400)  # sizes stay visible
    assert pair["floor_ok"] is False and pair["verdict"] is None
    assert pair["metrics"]["headline"] == {"a": None, "b": None, "diff": None, "ci95": None}
    appendix = res[hk.APPENDIX]
    entry = appendix["arms"]["new"]["no_prefix"]
    assert (entry["clips"], entry["drives"], entry["scans"], entry["real_points"], entry["floor_ok"]) == (
        4,
        4,
        48,
        400,
        False,
    )
    assert entry["headline"] == pytest.approx(0.7)
    pair_entry = appendix["pairs"]["new-vs-ctl"]["no_prefix"]
    assert pair_entry["floor_ok"] is False and pair_entry["counts"]["a"]["clips"] == 4
    assert pair_entry["metrics"]["headline"]["diff"] == pytest.approx(0.1) and pair_entry["verdict"] is not None
    main_table, label, appendix_text = capsys.readouterr().out.partition(hk.APPENDIX_LABEL)
    assert label and "0.7000" not in main_table and "0.6000" not in main_table  # new 0.35 / 0.5, ctl 0.3 / 0.5
    assert "see the appendix" in main_table and "BELOW FLOOR" in main_table
    assert "0.7000" in appendix_text and "0.6000 -> 0.7000" in appendix_text
    assert hk.main([*argv, "--fail-below-floor"]) == 2
    assert hk.main([*argv, "--show-below-floor"]) == 0  # accepted, no effect
    assert json.loads(out.read_text())["arms"]["new"]["no_prefix"]["headline"] is None


def test_a_ci_with_no_defined_bootstrap_rep_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """When every resample draws only zero-ceiling drives, the CI and verdict are None and the JSON can be written."""
    keys, history = _clips(n_drives=2, per_drive=1, history_of_drive=lambda d: 0)
    rows = {keys[0]: _row(30, 100, 100, 0), keys[1]: _row(30, 100, 100, 50)}  # only the second drive has a ceiling
    monkeypatch.setattr(hk, "bootstrap_weights", lambda k, reps, seed: np.tile([2.0, 0.0], (reps, 1)))
    res = hk.score({"a": rows, "b": dict(rows)}, history, [("a", "b")], reps=20, floor=hk.Floor(0, 0, 0, 0))
    block = res["pairs"]["a-vs-b"]["all"]
    assert block["metrics"]["headline"]["a"] == pytest.approx(0.3 / 0.25)  # the point estimate is defined
    assert block["metrics"]["headline"]["ci95"] is None and block["verdict"] is None
    assert block["metrics"]["f1"]["ci95"] == [0.0, 0.0]  # metrics without a ceiling keep their CI
    json.dumps(res, allow_nan=False)
    assert "n/a" in hk.format_table(res)
    # Below the floor the same pair goes to the appendix, whose row prints n/a, not "None", for the verdict.
    small = hk.score({"a": rows, "b": dict(rows)}, history, [("a", "b")], reps=20)
    appendix_text = hk.format_table(hk.withhold_below_floor(small)).partition(hk.APPENDIX_LABEL)[2]
    pair_rows = [line for line in appendix_text.splitlines() if line.startswith("a-vs-b")]
    assert pair_rows and all("None" not in row and "n/a  n/a" in row for row in pair_rows)


@pytest.mark.parametrize("key", ["clip", "clip_000", "_0_1", "d1__1", "d1_0_"])
def test_a_clip_key_without_drive_start_end_is_refused(tmp_path: Path, key: str) -> None:
    """The drive (key up to the first '_') is the bootstrap cluster: a key of another shape would mis-count drives."""
    assert hk.drive_of("d1_0_1") == "d1" and hk.drive_of("8d2131f8-78dc_18089543473_18099543473") == "8d2131f8-78dc"
    with pytest.raises(ValueError, match="<drive>_<start>_<end>"):
        hk.drive_of(key)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"entries": [{"key": "d1_0_1", hk.HISTORY_FIELD: 0}, {"key": key, hk.HISTORY_FIELD: 0}]})
    )
    with pytest.raises(ValueError, match="manifest.json: clip key"):
        hk.load_history(manifest)
    _write_counts(tmp_path / "a", {key: _row(30, 100, 100, 50)})
    with pytest.raises(ValueError, match="does not have the shape"):
        hk.load_counts(tmp_path / "a", G)


def test_arms_report_manifest_coverage_and_pairs_report_unshared_clips() -> None:
    keys, history = _clips(n_drives=6, per_drive=1, history_of_drive=lambda d: 0 if d < 4 else 1)
    a = {k: _row(30, 100, 100, 60) for k in keys[1:]}  # misses one no-history clip
    b = {k: _row(30, 100, 100, 60) for k in keys[:3]}  # misses one no-history and both history clips
    res = hk.score({"a": a, "b": b}, history, [("a", "b")], reps=10, floor=hk.Floor(0, 0, 0, 0))
    arms = res["arms"]
    assert (arms["a"]["no_prefix"]["manifest_clips"], arms["a"]["no_prefix"]["missing_clips"]) == (4, 1)
    assert (arms["b"]["all"]["manifest_clips"], arms["b"]["all"]["missing_clips"]) == (6, 3)
    assert arms["a"]["prefix"]["missing_clips"] == 0
    pair = res["pairs"]["a-vs-b"]
    assert (pair["no_prefix"]["clips"], pair["no_prefix"]["clips_only_in_a"], pair["no_prefix"]["clips_only_in_b"]) == (
        2,
        1,
        1,
    )
    assert (pair["all"]["clips_only_in_a"], pair["all"]["clips_only_in_b"]) == (3, 1)
    assert "missing 1 of 4 manifest clips" in hk.format_table(res)


def test_below_floor_every_strict_f1_number_is_withheld(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The floor is a display rule for the whole Strict F1 family: F1, ceiling, precision, recall, persistent reads."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    pers = {"dit": (100, 20, 10), "ceiling": (100, 35, 15), "ngt_p": 60}  # within the ceiling's 50 matches
    _write_counts(tmp_path / "ctl", {k: _with_persistent(_row(30, 100, 100, 50), **pers) for k in keys})
    _write_counts(tmp_path / "new", {k: _with_persistent(_row(35, 100, 100, 50), **pers) for k in keys})
    out = tmp_path / "out.json"
    argv = ["--manifest", str(manifest), "--counts", f"new={tmp_path / 'new'}", "--counts", f"ctl={tmp_path / 'ctl'}"]
    argv += ["--pair", "new:ctl", "--reps", "20", "--out", str(out)]
    assert hk.main(argv) == 0
    res = json.loads(out.read_text())
    arm, pair = res["arms"]["new"]["all"], res["pairs"]["new-vs-ctl"]["all"]
    family = (*hk.METRICS, *hk.SECONDARY_METRICS)
    assert all(name in arm and arm[name] is None for name in family)
    assert (arm["clips"], arm["drives"], arm["scans"], arm["real_points"], arm["floor_ok"]) == (4, 4, 48, 400, False)
    assert set(pair["metrics"]) == set(family) and pair["verdict"] is None
    assert all(m == {"a": None, "b": None, "diff": None, "ci95": None} for m in pair["metrics"].values())
    assert pair["counts"]["a"]["scans"] == 48  # sample sizes stay
    entry = res[hk.APPENDIX]["arms"]["new"]["all"]
    assert entry["f1"] == pytest.approx(0.35) and entry["persistent_share"] == pytest.approx(0.6)
    pair_entry = res[hk.APPENDIX]["pairs"]["new-vs-ctl"]["all"]
    assert set(pair_entry["metrics"]) == set(family)
    assert pair_entry["metrics"]["recall"]["diff"] == pytest.approx(0.05)
    main_table, _, appendix_text = capsys.readouterr().out.partition(hk.APPENDIX_LABEL)
    for value in ("0.3500", "0.3000", "0.5000"):  # new F1, control F1, ceiling
        assert value not in main_table and value in appendix_text
    assert "appendix" in main_table


def test_the_appendix_table_shows_persistent_reads_and_paired_sample_sizes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    pers = {"dit": (100, 20, 10), "ceiling": (100, 35, 15), "ngt_p": 60}  # within the ceiling's 50 matches
    _write_counts(tmp_path / "ctl", {k: _with_persistent(_row(30, 100, 100, 50), **pers) for k in keys})
    _write_counts(tmp_path / "new", {k: _with_persistent(_row(35, 100, 100, 50), **pers) for k in keys})
    argv = ["--manifest", str(manifest), "--counts", f"new={tmp_path / 'new'}", "--counts", f"ctl={tmp_path / 'ctl'}"]
    argv += ["--pair", "new:ctl", "--reps", "20"]
    assert hk.main(argv) == 0
    out = capsys.readouterr()
    appendix = out.out.partition(hk.APPENDIX_LABEL)[2]
    arm_rows = [line for line in appendix.splitlines() if line.startswith("new ")]
    assert arm_rows and all("persistent_share 0.6000" in r and "persistent_recall" in r for r in arm_rows)
    pair_rows = [line for line in appendix.splitlines() if line.startswith("new-vs-ctl")]
    assert pair_rows and all("A: 4 clips, 4 drives, 48 scans, 400 real pts; B: 4 clips" in r for r in pair_rows)
    assert "has no effect" not in out.err
    assert hk.main([*argv, "--show-below-floor"]) == 0
    assert "--show-below-floor has no effect" in capsys.readouterr().err


def test_a_zero_ceiling_below_the_floor_goes_to_the_appendix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No real-vs-real match in a subset below the floor: an undefined headline in the appendix, not an error."""
    keys, history = _clips(n_drives=2, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 0) for k in keys})  # ceiling matches nothing
    _write_counts(tmp_path / "b", {k: _row(20, 100, 100, 0) for k in keys})
    out = tmp_path / "out.json"
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--counts", f"b={tmp_path / 'b'}"]
    assert hk.main([*argv, "--pair", "a:b", "--reps", "10", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    entry = res[hk.APPENDIX]["arms"]["a"]["all"]
    assert entry["headline"] is None and entry["ceiling"] == 0.0 and entry["f1"] == pytest.approx(0.3)
    pair = res[hk.APPENDIX]["pairs"]["a-vs-b"]["all"]
    assert pair["metrics"]["headline"]["diff"] is None and pair["verdict"] is None
    assert pair["metrics"]["f1"]["diff"] == pytest.approx(0.1)
    assert res["arms"]["a"]["all"]["f1"] is None  # nothing below the floor in the main blocks
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)  # test-only floor
    with pytest.raises(ValueError, match="ceiling is zero"):  # at the floor it is still an error
        hk.main(argv)


def _manifest(path: Path, mode: str, tau: float) -> Path:
    path.write_text(
        json.dumps({"mode": mode, "tau": tau, "cutoff_rule": "r", "calibration": {"desc": "c", "clips": 64}})
    )
    return path


def test_only_a_density_matched_cutoff_is_a_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An arm whose counts carry no cut-off, or one other than the density-matched tau* (e.g. a 0.5 decode), is not
    a result at any size: its numbers and its pairs go to the appendix, labelled. A --cutoff-manifest gives the
    cut-off of count files that do not record one (the published ones)."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(35, 100, 100, 50) for k in keys}, cutoff=None)  # published-style files
    _write_counts(tmp_path / "b", {k: _row(30, 100, 100, 50) for k in keys})  # files that record tau*
    out = tmp_path / "out.json"
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)  # test-only floor
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--counts", f"b={tmp_path / 'b'}"]
    argv += ["--pair", "a:b", "--reps", "10", "--out", str(out)]

    assert hk.main(argv) == 0  # a: no cut-off anywhere
    res = json.loads(out.read_text())
    assert res["meta"]["cutoffs"]["a"]["source"] == "none" and res["meta"]["cutoffs"]["b"]["source"] == "count files"
    assert res["arms"]["a"]["all"]["headline"] is None and res["arms"]["b"]["all"]["headline"] == pytest.approx(0.6)
    entry = res[hk.APPENDIX]["arms"]["a"]["all"]
    assert entry["floor_ok"] is True and entry["headline"] == pytest.approx(0.7)
    assert entry["reason"].startswith("not at a calibrated cut-off: no cut-off recorded")
    assert res["pairs"]["a-vs-b"]["all"]["verdict"] is None
    assert res[hk.APPENDIX]["pairs"]["a-vs-b"]["all"]["reason"].startswith("not at a calibrated cut-off: a:")
    text = capsys.readouterr().out
    assert "cut-off of a: unknown (none recorded) - not a result" in text and "cut-off of b: density tau=0.214" in text

    fixed = _manifest(tmp_path / "MANIFEST-0.5.json", "0.5", 0.5)
    assert hk.main([*argv, "--cutoff-manifest", f"a={fixed}"]) == 0  # a 0.5 decode: not a result either
    res = json.loads(out.read_text())
    assert res["arms"]["a"]["all"]["headline"] is None
    assert "cut-off mode '0.5'" in res[hk.APPENDIX]["arms"]["a"]["all"]["reason"]

    density = _manifest(tmp_path / "MANIFEST.json", "density", 0.214)
    assert hk.main([*argv, "--cutoff-manifest", f"a={density}"]) == 0  # the published files with their manifest
    res = json.loads(out.read_text())
    assert res["arms"]["a"]["all"]["headline"] == pytest.approx(0.7) and res[hk.APPENDIX] == {"arms": {}, "pairs": {}}
    assert res["pairs"]["a-vs-b"]["all"]["metrics"]["headline"]["diff"] == pytest.approx(0.1)
    assert res["meta"]["cutoffs"]["a"]["source"] == f"manifest {density}"
    with pytest.raises(ValueError, match="record cut-off"):  # files and manifest must agree
        hk.main([*argv, "--cutoff-manifest", f"b={fixed}"])


def test_the_command_line_can_only_raise_the_floor(tmp_path: Path) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 50) for k in keys})
    out = tmp_path / "out.json"
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--out", str(out)]
    for lower in (["--min-clips", "0"], ["--min-drives", "49"], ["--min-real-points", "1000"]):
        with pytest.raises(SystemExit):
            hk.main([*argv, *lower])
    assert hk.main([*argv, "--min-clips", "60", "--min-scans", "2000"]) == 0
    assert json.loads(out.read_text())["meta"]["floor"] == {
        "scans": 2000,
        "real_points": 100_000,
        "clips": 60,
        "drives": 50,
    }


def test_appendix_entries_carry_the_pooled_counters(tmp_path: Path) -> None:
    """The raw counters behind a withheld number go to the appendix with it (per arm, and per arm of a pair)."""
    keys, history = _clips(n_drives=3, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 0) for k in keys}  # zero ceiling: the counters show why the headline is undefined
    other = {k: _row(20, 100, 100, 0) for k in keys}
    res = hk.withhold_below_floor(hk.score({"a": rows, "b": other}, history, [("a", "b")], reps=10))
    entry, pair = res[hk.APPENDIX]["arms"]["a"]["all"], res[hk.APPENDIX]["pairs"]["a-vs-b"]["all"]
    assert entry["pooled_counts"][f"all|{G}_dit_tp"] == 90 and entry["pooled_counts"][f"all|{G}_lag1v2_tp"] == 0
    assert entry["pooled_counts"]["all|scans"] == 36 and "pooled_counts" not in res["arms"]["a"]["all"]
    assert pair["pooled_counts"]["b"][f"all|{G}_dit_tp"] == 60 and "pooled_counts" not in res["pairs"]["a-vs-b"]["all"]
    assert "[below the display floor]" in "\n".join(hk.format_appendix(res[hk.APPENDIX]))
    met = hk.withhold_below_floor(
        hk.score({"a": {k: _row(30, 100, 100, 50) for k in keys}}, history, [], floor=NO_FLOOR)
    )
    assert met["arms"]["a"]["all"]["pooled_counts"][f"all|{G}_dit_tp"] == 90  # a result keeps them in the main block


def test_a_cutoff_at_the_end_of_the_grid_is_labelled_not_hidden(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """V1's tau* is 0.95, the top of the calibration grid: still the density-matched cut-off, but clamped there. It is
    reported as such wherever the cut-off is reported, and the numbers stay results."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 50) for k in keys}, cutoff=None)
    top = _manifest(tmp_path / "MANIFEST.json", "density", 0.95)
    out = tmp_path / "out.json"
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)  # test-only floor
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--cutoff-manifest", f"a={top}"]
    assert hk.main([*argv, "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["meta"]["cutoffs"]["a"]["edge"] == "clamped at the top of the cut-off grid: not a true density match"
    assert res["meta"]["cutoffs"]["a"]["problem"] is None and res["arms"]["a"]["all"]["headline"] == pytest.approx(0.6)
    assert "clamped at the top of the cut-off grid: not a true density match" in capsys.readouterr().out
    assert hk.cutoff_edge({"mode": "density", "tau": 0.5, "edge": "above_1_at_highest_tau"}) == "above_1_at_highest_tau"
    assert hk.cutoff_edge({"mode": "density", "tau": 0.2142}) is None


def test_fail_below_floor_also_fails_an_uncalibrated_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 50) for k in keys}, cutoff=None)
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)  # test-only floor: only the cut-off is wrong
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}"]
    assert hk.main(argv) == 0 and hk.main([*argv, "--fail-below-floor"]) == 2
    density = _manifest(tmp_path / "MANIFEST.json", "density", 0.2)
    assert hk.main([*argv, "--cutoff-manifest", f"a={density}", "--fail-below-floor"]) == 0


def test_cutoff_of_reads_a_redecode_manifest(tmp_path: Path) -> None:
    assert hk.cutoff_of(tmp_path) is None
    manifest = {"mode": "density", "tau": 0.214, "cutoff_rule": "r", "calibration": {"desc": "c", "clips": 64}}
    manifest["calibration"]["density_edge"] = None
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    assert hk.cutoff_of(tmp_path) == {
        "mode": "density",
        "tau": 0.214,
        "rule": "r",
        "calibration_set": "c",
        "calibration_clips": 64,
        "edge": None,
    }


def test_the_persistent_read_meets_the_floor_on_its_own_scans() -> None:
    """The persistent read can cover fewer scans than the headline (the last scan has no next scan): with the
    headline at the floor and the read below it, only the read moves to the appendix, with its counters and size."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {}
    for k in keys:
        row = _with_persistent(_row(30, 100, 100, 50), dit=(100, 20, 10), ceiling=(100, 45, 15), ngt_p=60)
        for side in ("dit", "lag1v2"):
            row[f"all|{G}_{side}_pers_scans"] = 11.0  # one scan fewer than the headline's 12
        rows[k] = row
    floor = hk.Floor(scans=48, real_points=0, clips=0, drives=0)  # 48 headline scans pass, 44 persistent ones do not
    res = hk.withhold_below_floor(hk.score({"a": rows, "b": dict(rows)}, history, [("a", "b")], reps=10, floor=floor))
    arm = res["arms"]["a"]["all"]
    assert arm["floor_ok"] is True and arm["headline"] == pytest.approx(0.6)  # the headline is a result
    assert arm["persistent_sample_size"]["scans"] == 44 and arm["persistent_sample_size"]["floor_ok"] is False
    assert all(arm[name] is None for name in hk.SECONDARY_METRICS)
    assert not any("_pers_" in name for name in arm["pooled_counts"])
    entry = res[hk.APPENDIX]["arms"]["a"]["all"]
    assert entry["reason"] == "persistent-point read below the display floor" and entry["persistent_share"] is not None
    assert entry["pooled_counts"][f"all|{G}_dit_pers_scans"] == 44 and "headline" not in entry
    pair = res["pairs"]["a-vs-b"]["all"]
    assert pair["verdict"] is not None and pair["metrics"]["headline"]["diff"] == 0.0
    assert pair["metrics"]["persistent_share"] == {"a": None, "b": None, "diff": None, "ci95": None}
    pair_entry = res[hk.APPENDIX]["pairs"]["a-vs-b"]["all"]
    assert (
        set(pair_entry["metrics"]) == set(hk.SECONDARY_METRICS) and pair_entry["persistent_counts"]["a"]["scans"] == 44
    )
    assert "persistent-point read only" in "\n".join(hk.format_appendix(res[hk.APPENDIX]))


def test_a_grid_edge_label_travels_with_the_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", {k: _row(35, 100, 100, 50) for k in keys})
    _write_counts(tmp_path / "v1", {k: _row(30, 100, 100, 50) for k in keys}, cutoff=None)
    top = _manifest(tmp_path / "MANIFEST.json", "density", 0.95)
    out = tmp_path / "out.json"
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", NO_FLOOR)  # test-only floor
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--counts", f"v1={tmp_path / 'v1'}"]
    argv += ["--pair", "a:v1", "--reps", "10", "--cutoff-manifest", f"v1={top}", "--out", str(out)]
    assert hk.main(argv) == 0
    res = json.loads(out.read_text())
    edge = "clamped at the top of the cut-off grid: not a true density match"
    assert all(block["cutoff_edge"] == edge for block in res["arms"]["v1"].values())
    assert all("cutoff_edge" not in block for block in res["arms"]["a"].values())
    assert all(block["cutoff_edge"] == {"v1": edge} for block in res["pairs"]["a-vs-v1"].values())
    assert "(cut-off at the grid edge: v1; not a true density match)" in hk.format_table(res)


def test_the_persistent_read_is_floored_on_its_persistent_points_and_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1,000 scans and 100,000 real points, but only 100 persistent ones: the read (computed on the persistent points)
    is below the floor although its scans are not, and --fail-below-floor fails the run for it."""
    keys, history = _clips(n_drives=10, per_drive=1, history_of_drive=lambda d: 0)
    rows = {
        k: _with_persistent(
            _row(3000, 10_000, 10_000, 5000, scans=100), dit=(10_000, 5, 100), ceiling=(10_000, 8, 100), ngt_p=10
        )
        for k in keys
    }
    floor = hk.Floor(scans=1000, real_points=100_000, clips=10, drives=10)
    res = hk.withhold_below_floor(hk.score({"a": rows}, history, [], reps=10, floor=floor))
    arm = res["arms"]["a"]["all"]
    assert arm["floor_ok"] is True and arm["headline"] is not None  # the headline is a result
    size = arm["persistent_sample_size"]
    assert (size["scans"], size["real_points"], size["real_points_on_its_scans"]) == (1000, 100, 100_000)
    assert size["floor_ok"] is False and arm["persistent_recall"] is None
    assert res[hk.APPENDIX]["arms"]["a"]["all"]["reason"] == hk.PERSISTENT_BELOW_FLOOR

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(tmp_path / "a", rows)
    monkeypatch.setattr(hk, "DISPLAY_FLOOR", floor)  # test-only floor (10 clips on 10 drives)
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--reps", "10"]
    assert hk.main(argv) == 0 and hk.main([*argv, "--fail-below-floor"]) == 2


def test_the_persistent_reads_clips_and_drives_are_those_with_persistent_points() -> None:
    """50 drives, but every persistent point on one of them: the read has 1 clip and 1 drive, below a 50-drive floor."""
    keys, history = _clips(n_drives=50, per_drive=1, history_of_drive=lambda d: 0)
    rows = {}
    for i, k in enumerate(keys):
        ngt_p = 60 if i == 0 else 0
        rows[k] = _with_persistent(
            _row(30, 100, 100, 60), dit=(100, min(20, ngt_p), 10), ceiling=(100, min(45, ngt_p), 15), ngt_p=ngt_p
        )
    size = hk.persistent_sample_size(rows, keys, G, hk.Floor(scans=0, real_points=0, clips=50, drives=50))
    assert size is not None and (size["clips"], size["drives"], size["scans"]) == (1, 1, 12)  # the covered clip
    assert size["floor_ok"] is False


@pytest.mark.parametrize(
    "change, reason",
    [
        ({f"all|{G}_dit_pers_npred": 101.0}, "101 persistent-read generated points for 100 generated points"),
        (
            {f"all|{G}_dit_pers_tp_p": 25.0, f"all|{G}_dit_pers_tp_np": 10.0},
            "35 persistent-read matches for 30 matches",
        ),
        ({f"all|{G}_lag1v2_pers_tp_np": 45.0}, "45 matches on non-persistent points for 40 non-persistent real points"),
    ],
)
def test_persistent_counters_must_fit_the_headlines(tmp_path: Path, change: dict[str, float], reason: str) -> None:
    keys, _ = _clips(n_drives=1, per_drive=1, history_of_drive=lambda d: 0)
    good = _with_persistent(_row(30, 100, 100, 60), dit=(100, 20, 10), ceiling=(100, 45, 15), ngt_p=60)
    _write_counts(tmp_path / "bad", {keys[0]: {**good, **change}})
    with pytest.raises(ValueError, match="impossible counts") as err:
        hk.load_counts(tmp_path / "bad", G)
    assert reason in str(err.value)


def test_a_persistent_only_appendix_row_shows_the_reads_own_sample() -> None:
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {}
    for i, k in enumerate(keys):
        ngt_p = 60 if i < 2 else 0  # persistent points on 2 of the 4 clips
        row = _with_persistent(
            _row(30, 100, 100, 50), dit=(100, min(20, ngt_p), 10), ceiling=(100, min(45, ngt_p), 15), ngt_p=ngt_p
        )
        rows[k] = row
    floor = hk.Floor(scans=48, real_points=0, clips=4, drives=4)
    size = hk.persistent_sample_size(rows, keys, G, floor)
    assert size is not None and (size["clips"], size["scans"], size["real_points"]) == (
        2,
        24,
        120,
    )  # covered clips only
    res = hk.withhold_below_floor(hk.score({"a": rows, "b": dict(rows)}, history, [("a", "b")], reps=10, floor=floor))
    text = "\n".join(hk.format_appendix(res[hk.APPENDIX]))
    arm_row = next(line for line in text.splitlines() if line.startswith("a "))
    assert re.search(r"\s2\s+2\s+24\s+120\s", arm_row)  # clips, drives, scans, persistent points of the read
    pair_row = next(line for line in text.splitlines() if line.startswith("a-vs-b"))
    assert "A: 2 clips, 2 drives, 24 scans, 120 real pts" in pair_row


def test_records_without_a_scored_scan_do_not_count_as_clips_or_drives() -> None:
    """One real drive plus 49 all-zero records must not pass a 50-clip, 50-drive floor."""
    keys, history = _clips(n_drives=50, per_drive=1, history_of_drive=lambda d: 0)
    rows = {
        k: _row(3000, 10000, 10000, 5000, scans=1200) if i == 0 else _row(0, 0, 0, 0, scans=0)
        for i, k in enumerate(keys)
    }
    floor = hk.Floor(scans=1000, real_points=1000, clips=50, drives=50)
    size = hk.sample_size(rows, keys, G, floor)
    assert (size["clips"], size["drives"], size["floor_ok"]) == (1, 1, False)
    res = hk.withhold_below_floor(hk.score({"a": rows, "b": dict(rows)}, history, [("a", "b")], reps=10, floor=floor))
    assert res["arms"]["a"]["all"]["headline"] is None and "all" in res[hk.APPENDIX]["arms"]["a"]
    assert res["pairs"]["a-vs-b"]["all"]["verdict"] is None and "all" in res[hk.APPENDIX]["pairs"]["a-vs-b"]
    arm, pair = res["arms"]["a"]["all"], res["pairs"]["a-vs-b"]["all"]
    assert (arm["clips"], arm["drives"], arm["manifest_clips"], arm["missing_clips"]) == (1, 1, 50, 49)
    assert (pair["clips"], pair["drives"]) == (1, 1)  # as each arm's nested sample size
    entry = res[hk.APPENDIX]["pairs"]["a-vs-b"]["all"]
    assert (entry["clips"], entry["drives"]) == (1, 1)
    pair_row = next(
        line for line in hk.format_appendix(res[hk.APPENDIX]) if line.startswith("a-vs-b") and "All clips" in line
    )
    assert re.search(r"All clips\s+1\s+1\s", pair_row)
    fewer = {k: rows[k] for k in keys[:40]}  # arm c lacks 10 of the zero-scan records
    pair = hk.score({"a": rows, "c": fewer}, history, [("a", "c")], reps=10, floor=floor)["pairs"]["a-vs-c"]["all"]
    assert (pair["clips"], pair["clips_only_in_a"], pair["clips_only_in_b"]) == (1, 0, 0)  # empty records are no clips


def test_a_whole_withheld_block_keeps_the_persistent_reads_own_sample() -> None:
    """Below the headline floor the persistent read moves with the rest; its own sample (clips with persistent points)
    goes with it and is shown next to the headline's."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {}
    for i, k in enumerate(keys):
        ngt_p = 60 if i < 2 else 0  # persistent points on 2 of the 4 clips
        rows[k] = _with_persistent(
            _row(30, 100, 100, 50), dit=(100, min(20, ngt_p), 10), ceiling=(100, min(45, ngt_p), 15), ngt_p=ngt_p
        )
    floor = hk.Floor(scans=0, real_points=0, clips=10, drives=10)  # the headline itself is below the floor
    res = hk.withhold_below_floor(hk.score({"a": rows, "b": dict(rows)}, history, [("a", "b")], reps=10, floor=floor))
    arm = res[hk.APPENDIX]["arms"]["a"]["all"]
    assert arm["reason"] != hk.PERSISTENT_BELOW_FLOOR and arm["clips"] == 4
    assert (arm["persistent_sample_size"]["clips"], arm["persistent_sample_size"]["real_points"]) == (2, 120)
    pair = res[hk.APPENDIX]["pairs"]["a-vs-b"]["all"]
    assert pair["persistent_counts"]["a"]["clips"] == 2 and pair["counts"]["a"]["clips"] == 4
    text = "\n".join(hk.format_appendix(res[hk.APPENDIX]))
    arm_row = next(line for line in text.splitlines() if line.startswith("a ") and "all clips" in line.lower())
    assert "persistent read: 2 clips, 2 drives, 24 scans, 120 real pts" in arm_row
    pair_row = next(line for line in text.splitlines() if line.startswith("a-vs-b") and "all clips" in line.lower())
    assert "A: 4 clips" in pair_row and "persistent read: A: 2 clips, 2 drives, 24 scans, 120 real pts" in pair_row


@pytest.mark.parametrize("tau", [2.0, 1.0, 0.0, -0.2, 1.5])
def test_a_density_cutoff_outside_zero_to_one_is_not_calibrated(tau: float) -> None:
    assert "strictly between 0 and 1" in str(hk.cutoff_problem({"mode": "density", "tau": tau}))
    assert hk.cutoff_problem({"mode": "density", "tau": 0.5}) is None  # a cut-off inside the range is calibrated


def test_a_malformed_or_repeated_cutoff_is_refused_cleanly(tmp_path: Path) -> None:
    assert hk.cutoff_problem("0.214").startswith("the cut-off record is not a mapping")  # type: ignore[arg-type]
    assert hk.cutoff_edge(["density", 0.95]) is None  # type: ignore[arg-type]
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [{"key": k, hk.HISTORY_FIELD: history[k]} for k in keys]}))
    _write_counts(
        tmp_path / "a", {k: _row(30, 100, 100, 50) for k in keys}, cutoff={"mode": "density", "tau": float("nan")}
    )
    out = tmp_path / "out.json"
    argv = ["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--out", str(out)]
    assert hk.main(argv) == 0
    info = json.loads(out.read_text())["meta"]["cutoffs"]["a"]
    assert info["cutoff"]["tau"] is None and "no finite value" in info["problem"]  # null in the JSON, not NaN
    _write_counts(tmp_path / "s", {k: _row(30, 100, 100, 50) for k in keys}, cutoff="0.214")  # type: ignore[arg-type]
    assert hk.main(["--manifest", str(manifest), "--counts", f"s={tmp_path / 's'}"]) == 0  # labelled, not a crash
    density = _manifest(tmp_path / "MANIFEST.json", "density", 0.2)
    with pytest.raises(SystemExit):
        hk.main([*argv, "--cutoff-manifest", f"a={density}", "--cutoff-manifest", f"a={density}"])


@pytest.mark.parametrize("content", ["[0.214]", '{"mode": "density", "tau": 0.2, "calibration": [64]}'])
def test_a_malformed_cutoff_manifest_names_its_path(tmp_path: Path, content: str) -> None:
    path = tmp_path / "MANIFEST.json"
    path.write_text(content)
    with pytest.raises(ValueError, match="MANIFEST.json: .* must be a JSON object"):
        hk.read_cutoff_manifest(path)


@pytest.mark.parametrize(("gate_args", "metric"), [([], "sn_snrrange_sd"), (["--gate", "s"], "sn_osnr_sd")])
def test_the_printed_table_names_its_gate_without_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], gate_args: list[str], metric: str
) -> None:
    """The gate is printed on stdout (no ``--out`` needed), so a copied gate-v2 table cannot pass for gate v1."""
    keys, history = _clips(n_drives=2, per_drive=1, history_of_drive=lambda d: 0)
    gate = gate_args[1] if gate_args else G
    rows = {k: {n.replace(f"all|{G}_", f"all|{gate}_"): v for n, v in _row(30, 100, 100, 50).items()} for k in keys}
    _write_counts(tmp_path / "a", rows)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"entries": [{"key": k, "camera_condition_latents": h} for k, h in history.items()]})
    )
    hk.main(["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--reps", "10", *gate_args])
    assert f"Strict F1 gate: {metric}" in capsys.readouterr().out


def test_the_printed_table_names_its_doppler_gate_velocity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A copied table says whether the Doppler tolerance read the sensor velocity or the ego speed."""
    keys, history = _clips(n_drives=2, per_drive=1, history_of_drive=lambda d: 0)
    _write_counts(tmp_path / "a", {k: _row(30, 100, 100, 50) for k in keys})
    for f in (tmp_path / "a").rglob("*.json"):
        f.write_text(json.dumps({**json.loads(f.read_text()), "doppler_gate_velocity": "sensor"}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"entries": [{"key": k, "camera_condition_latents": h} for k, h in history.items()]})
    )
    hk.main(["--manifest", str(manifest), "--counts", f"a={tmp_path / 'a'}", "--reps", "10"])
    assert "Doppler gate velocity: sensor" in capsys.readouterr().out


def test_explicit_doppler_gate_labels_pair_a_loaded_arm_with_a_plain_arm(tmp_path: Path) -> None:
    """Vincent's example (note 93499891): a loaded sensor arm beside a plain arm with ``doppler_gates`` naming both
    'sensor' scores side by side AND paired; ``compare`` gets the validated labels, not the bare plain counts."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys}
    _write_arm(tmp_path / "new", rows, {k: f"{i:064x}" for i, k in enumerate(keys)}, "sensor")
    loaded = hk.load_counts(tmp_path / "new", G)
    plain = {k: dict(v) for k, v in loaded.items()}
    floor = hk.Floor(0, 0, 0, 0)
    gates = {"a": "sensor", "b": "sensor"}
    side = hk.score({"a": loaded, "b": plain}, history, [], gate=G, reps=10, floor=floor, doppler_gates=gates)
    assert side["arms"]["a"]
    for counts in ({"a": loaded, "b": plain}, {"a": plain, "b": loaded}, {"a": plain, "b": dict(plain)}):
        paired = hk.score(counts, history, [("a", "b")], gate=G, reps=10, floor=floor, doppler_gates=gates)
        assert paired["pairs"]["a-vs-b"]["all"]["metrics"]["headline"]["diff"] == pytest.approx(0.0)
    # a map that contradicts a loaded arm's recorded label is still refused, paired or not
    with pytest.raises(hk.MixedDopplerGateError):
        hk.score(
            {"a": loaded, "b": plain},
            history,
            [("a", "b")],
            gate=G,
            floor=floor,
            doppler_gates={"a": "ego_speed", "b": "ego_speed"},
        )
    # and a map that labels the two arms differently is refused before any comparison
    with pytest.raises(hk.MixedDopplerGateError):
        hk.score(
            {"a": plain, "b": dict(plain)},
            history,
            [("a", "b")],
            gate=G,
            floor=floor,
            doppler_gates={"a": "sensor", "b": "ego_speed"},
        )


def test_partially_unrecorded_motion_entries_warn_in_the_table_side_by_side_and_paired(tmp_path: Path) -> None:
    """Vincent's example (note 93499862): two shared sensor-mode clips, both arms record the same entry on one and
    neither records an entry on the other. Every unverified clip is listed in the table, side by side and per pair."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys[:2]}
    entries = {k: f"{i:064x}" for i, k in enumerate(keys)}
    for name in ("a", "b"):
        _write_arm(tmp_path / name, rows, entries, "sensor")
        for f in (tmp_path / name).rglob("*.json"):
            data = json.loads(f.read_text())
            if data["key"] == keys[1]:  # neither arm recorded an entry for the second clip
                del data["motion_entry"]
                f.write_text(json.dumps(data))
    arms = {n: hk.load_counts(tmp_path / n, G) for n in "ab"}
    floor = hk.Floor(0, 0, 0, 0)
    side = hk.score(arms, history, [], gate=G, reps=10, floor=floor)
    paired = hk.score(arms, history, [("a", "b")], gate=G, reps=10, floor=floor)
    assert side["motion_entry_check"]["side_by_side"]["unrecorded"] == 1
    side_text, paired_text = hk.format_table(side), hk.format_table(paired)
    assert "WARNING: side by side" in side_text and keys[1] in side_text and "1 of 2 shared clips" in side_text
    assert keys[0] not in side_text.split("WARNING")[1].split("\n\n")[0]  # the verified clip is not listed
    assert "WARNING: pair a-vs-b" in paired_text and keys[1] in paired_text.split("WARNING: pair a-vs-b")[1]
    # every unverified clip is listed, not just the first few
    many = hk.motion_entry_mismatches(
        {"a": {f"c{i}": None for i in range(12)}, "b": {f"c{i}": None for i in range(12)}}
    )
    text = "\n".join(hk.format_motion_entry_warnings({"side_by_side": many, "pairs": {}}))
    assert many["unrecorded"] == 12 and all(f"  c{i}\n" in text + "\n" for i in range(12))


def test_a_plain_arm_beside_a_loaded_arm_with_recorded_entries_is_flagged_unverified(tmp_path: Path) -> None:
    """Vincent's example (note 93503598): a loaded sensor arm paired with a plain arm (explicit gate map) still runs, and
    both the side-by-side and the paired table warn that the plain arm's motion cannot be verified. With no recorded
    entry on any arm there is nothing to compare and no warning."""
    keys, history = _clips(n_drives=4, per_drive=1, history_of_drive=lambda d: 0)
    rows = {k: _row(30, 100, 100, 50) for k in keys[:2]}
    _write_arm(tmp_path / "new", rows, {k: f"{i:064x}" for i, k in enumerate(keys)}, "sensor")
    loaded = hk.load_counts(tmp_path / "new", G)
    plain = {k: dict(v) for k, v in loaded.items()}
    floor = hk.Floor(0, 0, 0, 0)
    gates = {"a": "sensor", "b": "sensor"}
    for counts in ({"a": loaded, "b": plain}, {"a": plain, "b": loaded}):
        side = hk.score(counts, history, [], gate=G, reps=10, floor=floor, doppler_gates=gates)
        paired = hk.score(counts, history, [("a", "b")], gate=G, reps=10, floor=floor, doppler_gates=gates)
        assert "WARNING: side by side" in hk.format_table(side)
        assert paired["pairs"]["a-vs-b"]["all"]["metrics"]["headline"]["diff"] == pytest.approx(0.0)
        text = hk.format_table(paired)
        assert "WARNING: pair a-vs-b" in text and "WARNING: side by side" in text
        assert all(key in text for key in keys[:2]) and "mismatch" not in text.lower().replace("mismatched", "")
    # no arm records an entry: not checked
    _write_arm(tmp_path / "bare", rows, None, "sensor")
    bare = hk.load_counts(tmp_path / "bare", G)
    result = hk.score(
        {"a": bare, "b": dict(bare)}, history, [("a", "b")], gate=G, reps=10, floor=floor, doppler_gates=gates
    )
    assert "motion_entry_check" not in result

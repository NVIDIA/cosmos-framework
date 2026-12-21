# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cosmos_framework.tools.tokenizer.radar.cluster_score import merge

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _headline_file(path: Path, arm_names: list[str], pair: str | None) -> None:
    def arm(head: float | None) -> dict:
        return {s: {"headline": head, "f1": 0.5, "ceiling": 0.6, "clips": 60, "scans": 720, "floor_ok": head is not None}
                for s in ("no_prefix", "prefix", "all")}  # fmt: skip

    data = {"arms": {n: arm(0.4 if i == 0 else None) for i, n in enumerate(arm_names)}, "pairs": {}}
    if pair:
        data["pairs"][pair] = {
            "no_prefix": {"clips": 55, "floor_ok": True, "verdict": "no difference",
                          "metrics": {"headline": {"a": 0.4, "b": 0.41, "diff": -0.01, "ci95": [-0.03, 0.01]}}},
            "all": {"clips": 5, "floor_ok": False, "verdict": None, "metrics": {"headline": {"a": 0.4, "b": 0.4, "diff": None, "ci95": None}}},
        }  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_merge_keeps_groups_apart_and_never_invents_a_withheld_number(tmp_path: Path) -> None:
    _headline_file(tmp_path / "headline" / "headline.json", ["a", "b"], "a-vs-b")
    _headline_file(tmp_path / "headline" / "headline-front_left.json", ["s@front_left"], None)
    summary = merge.write_summary(tmp_path)
    arms = {(r["group"], r["unit"], r["subset"]): r for r in summary["arms"]}
    assert arms[("all", "a", "no_prefix")]["headline"] == 0.4
    assert arms[("all", "b", "no_prefix")]["headline"] is None and arms[("all", "b", "no_prefix")]["floor_ok"] is False
    assert ("front_left", "s@front_left", "all") in arms
    pairs = {(r["pair"], r["subset"]): r for r in summary["pairs"]}
    assert pairs[("a-vs-b", "no_prefix")]["diff"] == -0.01 and pairs[("a-vs-b", "all")]["diff"] is None
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    md = (tmp_path / "summary.md").read_text()
    assert "-0.0100 [-0.0300, +0.0100]" in md and "n/a" in md and "higher is better" in md


def test_merge_without_headline_files_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        merge.merge_headlines(tmp_path)


def test_a_grid_edge_cutoff_is_carried_into_both_summaries(tmp_path: Path) -> None:
    _headline_file(tmp_path / "headline" / "headline.json", ["a", "b"], "a-vs-b")
    path = tmp_path / "headline" / "headline.json"
    data = json.loads(path.read_text())
    edge = "clamped at the top of the cut-off grid"
    data["arms"]["a"]["all"]["cutoff_edge"] = edge
    data["pairs"]["a-vs-b"]["no_prefix"]["cutoff_edge"] = {"a": edge}
    path.write_text(json.dumps(data))
    summary = merge.write_summary(tmp_path)
    arms = {(r["unit"], r["subset"]): r for r in summary["arms"]}
    pairs = {(r["pair"], r["subset"]): r for r in summary["pairs"]}
    assert arms[("a", "all")]["cutoff_edge"] == edge and arms[("a", "prefix")]["cutoff_edge"] is None
    assert pairs[("a-vs-b", "no_prefix")]["cutoff_edge"] == {"a": edge}
    md = (tmp_path / "summary.md").read_text()
    assert md.count("not a true density match") == 2 and f"a: {edge}" in md


def test_missing_clips_and_unpaired_or_different_scans_are_carried_into_both_summaries(tmp_path: Path) -> None:
    _headline_file(tmp_path / "headline" / "headline.json", ["a", "b"], "a-vs-b")
    path = tmp_path / "headline" / "headline.json"
    data = json.loads(path.read_text())
    data["arms"]["a"]["all"].update({"manifest_clips": 60, "missing_clips": 7})
    data["arms"]["b"]["all"].update({"manifest_clips": 60, "missing_clips": 0})
    data["pairs"]["a-vs-b"]["no_prefix"].update(
        {"clips_only_in_a": 3, "clips_only_in_b": 1, "clips_with_other_real_scans": 5}
    )
    path.write_text(json.dumps(data))
    summary = merge.write_summary(tmp_path)
    arms = {(r["unit"], r["subset"]): r for r in summary["arms"]}
    pairs = {(r["pair"], r["subset"]): r for r in summary["pairs"]}
    assert arms[("a", "all")]["missing_clips"] == 7 and arms[("b", "all")]["missing_clips"] == 0
    pair = pairs[("a-vs-b", "no_prefix")]
    assert (pair["clips_only_in_a"], pair["clips_only_in_b"], pair["clips_with_other_real_scans"]) == (3, 1, 5)
    md = (tmp_path / "summary.md").read_text()
    assert "7 of 60 manifest clips not scored" in md
    assert "4 scored clips only in one arm (A 3, B 1), left out" in md
    assert "5 shared clips have different real scans" in md
    clean = (tmp_path / "summary.md").read_text().count("manifest clips not scored")
    assert clean == 1  # the complete arm carries no such note


def _with_meta(path: Path, **meta: str) -> None:
    data = json.loads(path.read_text())
    data["meta"] = meta
    path.write_text(json.dumps(data))


def test_the_gate_of_each_headline_is_carried_into_both_summaries(tmp_path: Path) -> None:
    """A copied summary must say which Strict F1 gate (and ceiling) its numbers are, not assume one."""
    _headline_file(tmp_path / "headline" / "headline.json", ["a", "b"], "a-vs-b")
    _with_meta(tmp_path / "headline" / "headline.json", gate="v", gate_metric="sn_snrrange_sd", ceiling="ceiling_v2")
    summary = merge.write_summary(tmp_path)
    for row in (*summary["arms"], *summary["pairs"]):
        assert (row["gate"], row["gate_metric"], row["ceiling_definition"]) == ("v", "sn_snrrange_sd", "ceiling_v2")
    assert summary["gate_metrics"] == ["sn_snrrange_sd"]
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    md = (tmp_path / "summary.md").read_text()
    assert "Strict F1, gate sn_snrrange_sd" in md and "ceiling_v2" in md


def test_a_gate_v1_headline_is_labelled_gate_v1_and_never_gate_v2(tmp_path: Path) -> None:
    _headline_file(tmp_path / "headline" / "headline.json", ["a", "b"], "a-vs-b")
    _with_meta(tmp_path / "headline" / "headline.json", gate="s", gate_metric="sn_osnr_sd", ceiling="ceiling_v1")
    summary = merge.write_summary(tmp_path)
    assert summary["gate_metrics"] == ["sn_osnr_sd"] and {r["ceiling_definition"] for r in summary["arms"]} == {
        "ceiling_v1"
    }
    md = (tmp_path / "summary.md").read_text()
    assert "sn_osnr_sd" in md and "ceiling_v1" in md
    assert "sn_snrrange_sd" not in md and "ceiling v2" not in md and "ceiling_v2" not in md


def test_a_headline_that_does_not_name_its_gate_is_reported_as_not_recorded(tmp_path: Path) -> None:
    _headline_file(tmp_path / "headline" / "headline.json", ["a", "b"], "a-vs-b")
    summary = merge.write_summary(tmp_path)
    assert summary["gate_metrics"] == [] and all(r["gate_metric"] is None for r in summary["arms"])
    md = (tmp_path / "summary.md").read_text()
    assert "gate not recorded" in md and "sn_" not in md


def test_groups_with_different_gates_are_told_apart_in_the_tables(tmp_path: Path) -> None:
    _headline_file(tmp_path / "headline" / "headline.json", ["a", "b"], "a-vs-b")
    _with_meta(tmp_path / "headline" / "headline.json", gate="v", gate_metric="sn_snrrange_sd", ceiling="ceiling_v2")
    _headline_file(tmp_path / "headline" / "headline-front_left.json", ["s@front_left"], None)
    _with_meta(
        tmp_path / "headline" / "headline-front_left.json", gate="s", gate_metric="sn_osnr_sd", ceiling="ceiling_v2"
    )
    summary = merge.write_summary(tmp_path)
    assert summary["gate_metrics"] == ["sn_osnr_sd", "sn_snrrange_sd"]
    md = (tmp_path / "summary.md").read_text()
    assert "| gate |" in md and "| sn_osnr_sd |" in md and "| sn_snrrange_sd |" in md

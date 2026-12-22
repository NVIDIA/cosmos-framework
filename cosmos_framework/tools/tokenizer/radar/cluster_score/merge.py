# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Merge the per-group headline files of a run into one summary (JSON and a Markdown table).

Values are copied from the main blocks of ``dit_headline_kpi``'s output, so a subset below the display floor (or not
at a calibrated cut-off) is ``null`` here and listed under ``appendix_below_floor`` there; the summary never shows a
number the headline withheld. Per-sensor groups stay separate rows, one per (arm, sensor).

The Strict F1 gate and the ceiling definition each headline file was scored with (its ``meta``) are copied onto every
row and named in the table headings, so a copied summary says which score it holds. A headline that does not name its
gate (made before the gate was recorded) is reported as "not recorded", never assumed.

The ceiling an arm is scored against depends on the motion fitted for each clip. Arms given one shared motion cache
(``--motion-cache``) are scored against the cache's motion; arms without it fit the motion from their own map control raster
and can differ. The counts status files record which cache each arm was configured with, and the summary says whether all
arms were given the same cache directory. That is a statement about the configuration, not a check that every compared clip
was looked up with the same motion (the scorer looks motion up by clip and sidecar timing).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

SUBSET_ORDER = ("no_prefix", "prefix", "all")


def _scoring(meta: Mapping[str, Any]) -> dict[str, Any]:
    """The gate and ceiling definition a headline file was scored with, as it recorded them (``None`` when it did not)."""
    return {
        "gate": meta.get("gate"),  # counter prefix: "v" = gate v2, "s" = gate v1
        "gate_metric": meta.get("gate_metric"),  # the gate's name, e.g. "sn_snrrange_sd"
        "ceiling_definition": meta.get("ceiling"),  # e.g. "ceiling_v2"
    }


def _arm_row(group: str, unit: str, subset: str, block: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "group": group,
        "unit": unit,
        "subset": subset,
        **_scoring(meta),
        "headline": block.get("headline"),
        "f1": block.get("f1"),
        "ceiling": block.get("ceiling"),
        "clips": block.get("clips"),
        "scans": block.get("scans"),
        "floor_ok": block.get("floor_ok"),
        "cutoff_edge": block.get("cutoff_edge"),  # set when calibration hit the grid edge: not a true density match
        "manifest_clips": block.get("manifest_clips"),
        "missing_clips": block.get(
            "missing_clips"
        ),  # manifest clips this arm did not score: not the same clips as an arm with fewer missing
    }


def _pair_row(group: str, name: str, subset: str, block: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    headline = (block.get("metrics") or {}).get("headline") or {}
    return {
        "group": group,
        "pair": name,
        "subset": subset,
        **_scoring(meta),
        "a": headline.get("a"),
        "b": headline.get("b"),
        "diff": headline.get("diff"),
        "ci95": headline.get("ci95"),
        "verdict": block.get("verdict"),
        "clips": block.get("clips"),
        "floor_ok": block.get("floor_ok"),
        "cutoff_edge": block.get("cutoff_edge"),  # {arm: label} of the arms whose cut-off hit the grid edge
        "clips_only_in_a": block.get("clips_only_in_a"),  # scored clips only one arm has (left out of the pair)
        "clips_only_in_b": block.get("clips_only_in_b"),
        "clips_with_other_real_scans": block.get("clips_with_other_real_scans"),  # matched by clip, not by scan
    }


def ceiling_sharing(out_root: Path) -> dict[str, Any]:
    """The motion cache each unit's counts used (from ``status/*.counts.json``) and whether all units share one.

    ``same_motion_cache_configured`` is ``True`` when every unit was given the same cache directory, ``False`` when at
    least two units were not, and ``None`` when fewer than two units are on record (nothing to compare). It records the
    configuration only: it does not prove the compared clips used the same motion entry.
    """
    caches: dict[str, str | None] = {}
    for path in sorted((out_root / "status").glob("*.counts.json")):
        record = json.loads(path.read_text())
        caches[str(record["unit"])] = record.get("motion_cache")
    shared: bool | None = None
    if len(caches) >= 2:
        shared = len(set(caches.values())) == 1 and None not in caches.values()
    return {"motion_cache": caches, "same_motion_cache_configured": shared}


def merge_headlines(out_root: Path) -> dict[str, Any]:
    """Rows of every ``headline*.json`` under ``out_root/headline``, ordered by group, unit and subset."""
    arms: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    files = sorted((out_root / "headline").glob("headline*.json"))
    if not files:
        raise FileNotFoundError(f"no headline files under {out_root / 'headline'}")
    for path in files:
        group = "all" if path.name == "headline.json" else path.stem[len("headline-") :]
        data = json.loads(path.read_text())
        meta = data.get("meta") or {}
        for unit, subsets in data["arms"].items():
            arms += [_arm_row(group, unit, s, subsets[s], meta) for s in SUBSET_ORDER if s in subsets]
        for name, subsets in data["pairs"].items():
            pairs += [_pair_row(group, name, s, subsets[s], meta) for s in SUBSET_ORDER if s in subsets]
    gate_metrics = sorted({r["gate_metric"] for r in (*arms, *pairs) if r["gate_metric"]})
    return {
        "headline_files": [str(p.relative_to(out_root)) for p in files],  # the run directory is renamed afterwards
        "gate_metrics": gate_metrics,
        **ceiling_sharing(out_root),
        "arms": arms,
        "pairs": pairs,
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _edge_text(edge: Any) -> str:
    """Empty for a true density match; else the grid-edge qualification (a label, or ``{arm: label}`` for a pair)."""
    if not edge:
        return ""
    labels = "; ".join(f"{a}: {e}" for a, e in edge.items()) if isinstance(edge, Mapping) else str(edge)
    return f"cut-off at the grid edge, not a true density match ({labels})"


def _arm_note(row: Mapping[str, Any]) -> str:
    notes = [_edge_text(row.get("cutoff_edge"))]
    if row.get("missing_clips"):
        notes.append(f"{row['missing_clips']} of {row['manifest_clips']} manifest clips not scored")
    return "; ".join(n for n in notes if n)


def _pair_note(row: Mapping[str, Any]) -> str:
    notes = [_edge_text(row.get("cutoff_edge"))]
    only = (row.get("clips_only_in_a") or 0) + (row.get("clips_only_in_b") or 0)
    if only:
        notes.append(
            f"{only} scored clips only in one arm (A {row['clips_only_in_a']}, B {row['clips_only_in_b']}), left out"
        )
    if row.get("clips_with_other_real_scans"):
        notes.append(
            f"{row['clips_with_other_real_scans']} shared clips have different real scans in the two arms (matched by clip, not by scan)"
        )
    return "; ".join(n for n in notes if n)


def _score_label(summary: Mapping[str, Any]) -> str:
    """``Strict F1, gate <name(s)> / <ceiling definition(s)>`` as the headline files recorded them."""
    rows = [*summary["arms"], *summary["pairs"]]
    gates = ", ".join(summary.get("gate_metrics") or []) or "not recorded"
    ceilings = ", ".join(sorted({r["ceiling_definition"] for r in rows if r.get("ceiling_definition")}))
    return f"Strict F1, gate {gates} / {ceilings or 'ceiling not recorded'}"


def _ceiling_note(summary: Mapping[str, Any]) -> str | None:
    """One line on whether the arms were given one motion cache (``None`` when there is nothing to compare)."""
    shared, caches = summary.get("same_motion_cache_configured"), summary.get("motion_cache") or {}
    if shared is None:
        return None
    if shared:
        return (
            f"Ceiling: all arms were given the same motion cache ({next(iter(caches.values()))}). This records the "
            "configuration only; it does not check that every compared clip used the same motion entry."
        )
    per_arm = ", ".join(f"{unit}: {cache or 'own raster'}" for unit, cache in caches.items())
    return (
        "Ceiling: the arms were not given the same motion cache. Without one, each arm's ceiling is fitted from its own "
        "map control raster, so arms with different rasters (plain map vs track fit) can differ by about 1e-4 relative; "
        f"compare only arms with equivalent control rasters, or re-run with --motion-cache. Motion cache per arm: {per_arm}."
    )


def format_markdown(summary: Mapping[str, Any]) -> str:
    """Two tables; higher is better for every number (Strict F1 over the ceiling, as labelled in the headings).

    When the groups were scored with different gates a ``gate`` column is added, so no row is read under another's gate.
    """
    mixed = len(summary.get("gate_metrics") or []) > 1

    def gate_cell(row: Mapping[str, Any]) -> str:
        return f" {row.get('gate_metric') or 'not recorded'} |" if mixed else ""

    label = _score_label(summary)
    lines = [f"## Arms (headline = {label}; higher is better; n/a = below the floor or not calibrated)", ""]
    if note := _ceiling_note(summary):
        lines += [note, ""]
    gate_head, gate_rule = (" gate |", "---|") if mixed else ("", "")
    lines += [
        f"| unit |{gate_head} subset | headline | F1 | ceiling | clips | scans | note |",
        f"|---|{gate_rule}---|---|---|---|---|---|---|",
    ]
    for r in summary["arms"]:
        lines.append(
            f"| {r['unit']} |{gate_cell(r)} {r['subset']} | {_fmt(r['headline'])} | {_fmt(r['f1'])} | {_fmt(r['ceiling'])} "
            f"| {r['clips']} | {r['scans']} | {_arm_note(r)} |"
        )
    if summary["pairs"]:
        lines += ["", f"## Pairs (A minus control B; before = B, after = A; {label})", ""]
        lines += [
            f"| pair |{gate_head} subset | B | A | diff [95% CI] | verdict | clips | note |",
            f"|---|{gate_rule}---|---|---|---|---|---|---|",
        ]
        for r in summary["pairs"]:
            ci = r["ci95"]
            delta = "n/a" if r["diff"] is None or ci is None else f"{r['diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
            lines.append(
                f"| {r['pair']} |{gate_cell(r)} {r['subset']} | {_fmt(r['b'])} | {_fmt(r['a'])} | {delta} "
                f"| {r['verdict'] or 'n/a'} | {r['clips']} | {_pair_note(r)} |"
            )
    return "\n".join(lines) + "\n"


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` by replacing it with a new file, never through an existing inode.

    A hard link at ``path`` (or a file shared with another name) is left as it was: only the name is replaced.
    """
    fd, name = tempfile.mkstemp(
        prefix=f"{path.name}.", suffix=".tmp", dir=path.parent
    )  # a new file: never a planted link
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def validate_summary(out_root: Path, units: Collection[str], pair_keys: Collection[str]) -> None:
    """Raise ``ValueError`` unless ``out_root`` holds a complete summary of the run: both files, ``summary.json`` parsing,
    a row for every unit and pair the run was asked for, and ``summary.md`` the table of that very JSON (so neither is
    half-written or left over from another run). A run's results are published only after this passes."""
    try:
        summary = json.loads((out_root / "summary.json").read_text())
        markdown = (out_root / "summary.md").read_text()
    except (OSError, ValueError) as e:
        raise ValueError(f"summary.json / summary.md under {out_root} cannot be read: {e!r}") from e
    if not isinstance(summary, dict) or not all(isinstance(summary.get(k), list) for k in ("arms", "pairs")):
        raise ValueError(f"summary.json under {out_root} has no lists of arm and pair rows")
    for what, key, rows, expected in (
        ("unit", "unit", summary["arms"], units),
        ("pair", "pair", summary["pairs"], pair_keys),
    ):
        have = {r.get(key) for r in rows if isinstance(r, dict)}
        if missing := sorted(set(expected) - have):
            raise ValueError(f"summary.json under {out_root} has no row for {what} {', '.join(missing)}")
    try:
        table = format_markdown(summary)
    except (KeyError, TypeError, IndexError) as e:
        raise ValueError(f"summary.json under {out_root} has malformed rows: {e!r}") from e
    if markdown != table:
        raise ValueError(f"summary.md under {out_root} is not the table of summary.json")


def write_summary(out_root: Path) -> dict[str, Any]:
    summary = merge_headlines(out_root)
    write_text_atomic(out_root / "summary.json", json.dumps(summary, indent=1, allow_nan=False) + "\n")
    write_text_atomic(out_root / "summary.md", format_markdown(summary))
    return summary

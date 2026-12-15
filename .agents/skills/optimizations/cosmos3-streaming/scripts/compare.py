#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Score paired binary decisions aligned to the candidate's first exposed frames."""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(rows, arm):
    times = sorted(row[arm + "_ms"] for row in rows)
    tp = sum(row["truth"] == row[arm] == 1 for row in rows)
    fp = sum(row["truth"] == 0 and row[arm] == 1 for row in rows)
    fn = sum(row["truth"] == 1 and row[arm] == 0 for row in rows)
    tn = len(rows) - tp - fp - fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": ratio(tp + tn, len(rows)),
        "max_ms": times[-1],
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
        "p50_ms": statistics.median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
    }


def coverage(windows):
    """Count every boundary independently, even when pooled metrics share frames."""
    incomplete = [window for window in windows if window["observations"] < 8]
    warnings = []
    if incomplete:
        warnings.append(
            f"{len(incomplete)} of {len(windows)} resets have fewer than eight observed replies. "
            "First-eight metrics include partial windows. Extend the run before deciding."
        )
    if not windows:
        warnings.append("No reset was observed. Post-reset quality is unknown.")
    return {
        "resets": len(windows),
        "complete_windows": len(windows) - len(incomplete),
        "incomplete_windows": incomplete,
        "warnings": warnings,
    }


def compare(source, *, allow_no_reset=False):
    groups = defaultdict(list)
    expected = defaultdict(int)
    last_reset = {}
    resets = []
    history = defaultdict(list)
    for raw in csv.DictReader(source):
        clip = raw["clip"].strip()
        index = int(raw["frame_index"])
        if not clip or index != expected[clip]:
            raise ValueError(f"Expected {clip!r} frame {expected[clip]}, got {index}")
        expected[clip] += 1
        # A lagged task keeps the initial replies in the trace for alignment.
        # Validate that every scored target is the annotation from three turns ago.
        if "current_truth" in raw:
            current = int(raw["current_truth"])
            if current not in (0, 1):
                raise ValueError(f"Invalid current label at {clip} frame {index}")
            history[clip].append(current)
            if index < 3:
                if raw["truth"] or raw["target_frame_index"] or int(raw["first_exposed"]):
                    raise ValueError("The first three observations have no lagged target and must precede resets")
                continue
            if int(raw["target_frame_index"]) != index - 3 or int(raw["truth"]) != history[clip][index - 3]:
                raise ValueError(f"Incorrect history target at {clip} frame {index}")
        row = {key: int(raw[key]) for key in ("first_exposed", "truth", "baseline", "candidate")}
        if any(value not in (0, 1) for value in row.values()):
            raise ValueError(f"Expected binary labels and flags at {clip} frame {index}")
        for key in ("baseline_ms", "candidate_ms"):
            value = float(raw[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid latency at {clip} frame {index}")
            row[key] = value
        groups["all"].append(row)
        if "current_truth" in raw and row["truth"] != current:
            groups["history_changes"].append(row)
        if row["first_exposed"]:
            if index == 0:
                raise ValueError("A fresh session's first frame cannot follow a refill")
            resets.append((clip, index))
            last_reset[clip] = index
            groups["first_exposed"].append(row)
        if clip in last_reset:
            groups["post"].append(row)
            if index - last_reset[clip] < 8:
                groups["first_eight"].append(row)
        else:
            groups["pre"].append(row)
        if index and not row["first_exposed"]:
            groups["other_warm"].append(row)
    if not resets and not allow_no_reset:
        raise ValueError("No verified refill boundary. Mark the first affected prediction, not the idle trigger.")
    report = {
        key: {
            "n": len(rows),
            "disagreements": sum(r["baseline"] != r["candidate"] for r in rows),
            "baseline": metrics(rows, "baseline"),
            "candidate": metrics(rows, "candidate"),
        }
        for key, rows in groups.items()
    }
    report["coverage"] = coverage(
        [
            {"clip": clip, "first_exposed": start, "observations": min(8, expected[clip] - start)}
            for clip, start in resets
        ]
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.csv.open(newline="") as source:
        report = compare(source)
    for warning in report["coverage"]["warnings"]:
        print(f"WARNING: {warning}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Scored {report['all']['n']} paired frames. Saved {args.out}")


if __name__ == "__main__":
    main()

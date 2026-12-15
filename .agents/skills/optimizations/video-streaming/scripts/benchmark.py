#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Join labeled replay traces to scheduler telemetry to compare windows or measure repeatability."""

import argparse
import csv
import io
import json
import math
import re
import statistics
import sys
from pathlib import Path

from compare import compare, coverage

ASSETS = Path(__file__).resolve().parents[1] / "assets"
RING_VIDEO = "c4b959df36224815494e8d4d5c63d4a50b843c2feaeb43665c7696aa0ea5c972"
TASK_CONFIGS = {"current": "ring.json", "lag3": "ring_lag3.json"}
UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
LOG = re.compile(r"(REFILL_FRAME|REFILL_PROBE|REFILL_DONE|streaming re-prefill triggered:) req=(\S+) (.*)")


def boundaries(lines, session_id, n, *, require_done=True):
    """Pair per-request markers with the stock counter, ignoring interleaved cameras."""
    sid = re.sub(r"^\d+\.", "", session_id)
    request = re.compile(rf"stream-{re.escape(sid)}-{UUID}(?:-[0-9a-f]{{8}})?")
    owner = pending = probe = done = None
    resets = []
    for line in lines:
        match = LOG.search(re.sub(r"\x1b\[[0-9;]*m", "", line))
        if not match or not request.fullmatch(match[2]):
            continue
        kind, req, fields = match.groups()
        if (owner and owner != req) or done is not None:
            raise ValueError(f"Ambiguous or out-of-order scheduler records for {sid}")
        owner = req
        values = dict(re.findall(r"(\w+)=(\S+)", fields))
        if kind == "REFILL_PROBE":
            if probe is not None or pending is not None:
                raise ValueError("Duplicate or late diagnostic trigger")
            probe = int(values["frame"])
        elif kind == "REFILL_FRAME":
            if pending is not None or values["answered"] not in ("True", "False"):
                raise ValueError("Missing trigger or invalid answered marker")
            index = int(values["frame"])
            idle = values["answered"] == "True"
            start = index + int(idle)
            if not 0 <= index < n or start <= (resets[-1]["first_exposed"] if resets else 0):
                raise ValueError("Invalid or non-increasing refill boundary")
            if probe is not None and (index != probe or not idle):
                raise ValueError("Diagnostic trigger and actual scheduler boundary disagree")
            pending = dict(
                frame=index,
                answered=idle,
                first_exposed=start,
                observations=min(8, n - start),
                diagnostic=probe is not None,
            )
            probe = None
        elif kind == "REFILL_DONE":
            done = int(values["count"])
        else:
            if pending is None or int(values["count"]) != len(resets) + 1:
                raise ValueError(
                    "Unmatched reset. Ordinary engine logs lack frame indices. Use the instrumented image."
                )
            resets.append(
                dict(
                    pending,
                    count=int(values["count"]),
                    prior_max_position=int(values["prior_max_position"]),
                    surviving_tokens=int(values["surviving_tokens"]),
                )
            )
            pending = None
    if not owner or pending is not None or probe is not None or (require_done and done is None):
        raise ValueError(f"Incomplete telemetry for {sid}. Check the worker, instrumentation and end of the log.")
    if done is not None and done != len(resets):
        raise ValueError(f"Missing reset records for {sid}")
    return {"session_id": session_id, "request_id": owner, "boundaries": resets, "coverage": coverage(resets)}


def replay_task(config, task=None):
    """Recognize bundled prompts by content. Keep custom prompts unassigned unless declared."""
    if task is not None and task not in TASK_CONFIGS:
        raise ValueError("Unknown evaluation task. Use --task current or --task lag3.")
    for name, filename in TASK_CONFIGS.items():
        prompt = json.loads((ASSETS / filename).read_text())
        if all(config.get(key) == prompt[key] for key in ("system_prompt", "question")):
            if task is not None and task != name:
                raise ValueError(f"Task and prompt disagree. The recorded question requires --task {name}.")
            return name
    return task


def read_trace(path):
    trace = json.loads(path.read_text())
    if not trace["ok"] or trace["mode"] != "live" or trace["sampling"]["loop"]:
        raise ValueError("Require successful, non-looped endpoint replays")
    created, *frames, closed = trace["events"]
    session = created["reply"]
    if (
        created["status"] != 201
        or closed["method"] != "DELETE"
        or closed["status"] != 200
        or closed["reply"]["session_id"] != session["session_id"]
        or closed["reply"]["frames"] != len(frames)
        or closed["reply"]["closed"] is not True
    ):
        raise ValueError("Incomplete session")
    settings = dict(trace["request"])
    settings["retention"] = dict(session["retention"])
    window = settings["retention"].pop("max_video_segments")
    task = replay_task(settings, trace.get("task"))
    return session, frames, settings, window, trace["sampling"], task


def validate_limits(min_accuracy, max_first_ms):
    if min_accuracy is not None and not 0 < min_accuracy <= 1:
        raise ValueError("--min-accuracy must be a fraction greater than 0 and at most 1")
    if max_first_ms is not None and (not math.isfinite(max_first_ms) or max_first_ms <= 0):
        raise ValueError("--max-first-ms must be finite and positive")


def matched_resets(arms):
    # Token counts can differ even when the same predictions see the reset.
    def positions(arm):
        return [(r["first_exposed"], r["diagnostic"]) for r in arms[arm]["boundaries"]]

    return positions("baseline") == positions("candidate")


def repeatability(report, left, right):
    """Describe baseline-to-repeat variation on scored observations only."""
    group = report["all"]
    a, b = group["baseline"], group["candidate"]
    start = report["unscored_prefix"]
    deltas = [abs(y["client_ms"] - x["client_ms"]) for x, y in zip(left[start:], right[start:])]
    return {
        "disagreements": group["disagreements"],
        "disagreement_rate": group["disagreements"] / group["n"],
        "p50_delta_ms": b["p50_ms"] - a["p50_ms"],
        "p95_delta_ms": b["p95_ms"] - a["p95_ms"],
        "median_abs_delta_ms": statistics.median(deltas),
        "max_abs_delta_ms": max(deltas),
        "matched_resets": matched_resets(report["arms"]),
    }


def decision(report):
    """Apply explicit absolute requirements before comparing the two policies."""
    if report.get("mode") == "control":
        return None
    limits = report.get("limits", {})
    floor, deadline = limits.get("min_accuracy"), limits.get("max_first_ms")
    validate_limits(floor, deadline)
    if floor is None or deadline is None:
        return "Inconclusive. Specify both --min-accuracy and --max-first-ms from application requirements."
    arms = report["arms"]
    if any(arm["coverage"]["warnings"] for arm in arms.values()):
        return "Inconclusive. Collect complete reset windows for both configurations."

    if not matched_resets(arms):
        return "Inconclusive. Reset timing differs. Compare matched exposures."
    groups = ["all", "first_eight"]
    if report.get("task") == "lag3":
        groups.append("history_changes")
    for group in groups:
        if group not in report:
            return f"Inconclusive. No observations in {group}."
        a = report[group]["baseline"]
        if a["accuracy"] < floor or not a["tp"] or not a["tn"]:
            return (
                f"Inconclusive. Baseline accuracy in {group} is {a['accuracy']:.2%}. "
                f"Require at least {floor:.2%} and correct detections of both classes."
            )
    for name in ("baseline", "candidate"):
        worst = arms[name]["max_first_ms"]
        if worst > deadline:
            outcome = "Inconclusive." if name == "baseline" else "Keep baseline."
            return f"{outcome} {name.capitalize()} first reply after reset took {worst:g} ms, above {deadline:g} ms."
    for group in groups:
        b = report[group]["candidate"]
        if b["accuracy"] < floor:
            return f"Keep baseline. Candidate accuracy in {group} is {b['accuracy']:.2%}, below {floor:.2%}."
    for group in groups:
        a, b = report[group]["baseline"], report[group]["candidate"]
        if b["fn"] > a["fn"] or b["fp"] > a["fp"]:
            return (
                f"Keep baseline. In {group}, misses changed from {a['fn']} to {b['fn']} "
                f"and false alarms from {a['fp']} to {b['fp']}."
            )
    a, b = report["other_warm"]["baseline"], report["other_warm"]["candidate"]
    if b["p50_ms"] >= a["p50_ms"] or report["all"]["candidate"]["p95_ms"] > report["all"]["baseline"]["p95_ms"]:
        return "Keep baseline. Require lower ordinary median and no higher overall p95."
    return "Advance candidate to held-out trials. Quality and reset deadlines passed and latency improved on this clip."


def score(
    baseline,
    candidate,
    labels,
    log,
    out,
    *,
    expect_probe=None,
    task=None,
    control=False,
    min_accuracy=None,
    max_first_ms=None,
):
    validate_limits(min_accuracy, max_first_ms)
    a, left, cfg_a, wa, sampling, task_a = read_trace(baseline)
    b, right, cfg_b, wb, sampling_b, task_b = read_trace(candidate)
    if task_a != task_b:
        raise ValueError("Replay tasks differ. Use two traces recorded for the same task.")
    if task is not None and task_a is not None and task != task_a:
        raise ValueError(f"Scoring task and recorded prompt disagree. The replays require --task {task_a}.")
    if task is None:
        task = task_a
    if task not in TASK_CONFIGS:
        raise ValueError("Untagged custom traces require an explicit --task current or --task lag3.")
    lag = 3 if task == "lag3" else 0
    with labels.open(newline="") as source:
        truth = list(csv.DictReader(source))
    if sampling != sampling_b or not sampling["video_sha256"]:
        raise ValueError("Video or sampling mismatch")
    if labels.read_bytes() == (ASSETS / "ring.csv").read_bytes() and sampling["video_sha256"] != RING_VIDEO:
        raise ValueError("The bundled labels require the original robot video")
    if a["session_id"] == b["session_id"] or a["model"] != b["model"] or cfg_a != cfg_b:
        raise ValueError("Use fresh sessions of the same model with matching prompts, sampling and retention settings")
    if control and wa != wb:
        raise ValueError("A --control comparison requires identical window sizes")
    if not control and wa == wb:
        raise ValueError("Change max_video_segments or use --control to compare identical windows")
    if len(truth) <= lag or len(left) != len(right) or len(left) != len(truth):
        raise ValueError("Both traces and labels must cover exactly the same samples")
    arms = {}
    for name, session, window, frames in (("baseline", a, wa, left), ("candidate", b, wb, right)):
        with log.open(errors="replace") as lines:
            arm = boundaries(lines, session["session_id"], len(truth))
        if expect_probe is not None and [r["frame"] for r in arm["boundaries"] if r["diagnostic"]] != [expect_probe]:
            raise ValueError(f"{name} missing the controlled idle reset after frame {expect_probe}")
        for reset in arm["boundaries"]:
            if reset["first_exposed"] < lag:
                raise ValueError("Reset during the three unscored observations. Collect a later reset.")
            if reset["observations"]:
                frame = frames[reset["first_exposed"]]
                reset["exposure"] = {
                    key: frame[key]
                    for key in (
                        "start_unix_ns",
                        "end_unix_ns",
                        "source_index",
                        "source_time_s",
                        "jpeg_sha256",
                        "client_ms",
                    )
                }
        worst = max((r["exposure"]["client_ms"] for r in arm["boundaries"] if r["observations"]), default=None)
        arms[name] = dict(arm, window=window, max_first_ms=worst)
    starts = {r["first_exposed"] for r in arms["candidate"]["boundaries"]}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "clip",
            "frame_index",
            "first_exposed",
            "truth",
            "baseline",
            "candidate",
            "baseline_ms",
            "candidate_ms",
            "source_index",
            "source_time_s",
            "jpeg_sha256",
            *(["current_truth", "target_frame_index"] if lag else []),
        ]
    )
    for i, (x, y, label) in enumerate(zip(left, right, truth)):
        if not x["jpeg_sha256"] or x["jpeg_sha256"] != y["jpeg_sha256"]:
            raise ValueError(f"Image mismatch at frame {i}")
        predictions = []
        for event in (x, y):
            reply = event["reply"]
            if (
                event["status"] != 200
                or reply["frame_index"] != i
                or event["source_index"] != int(label["source_index"])
                or event["source_time_s"] is None
                or not math.isclose(event["source_time_s"], float(label["source_time_s"]), abs_tol=1e-6, rel_tol=0)
            ):
                raise ValueError(f"Frame order or label alignment failed at {i}")
            text = reply["text"].strip().lower()
            if text not in ("yes", "no"):
                raise ValueError(f"Invalid binary decision at frame {i}")
            predictions.append(int(text == "yes"))
        writer.writerow(
            [
                labels.stem,
                i,
                int(i in starts),
                truth[i - lag]["truth"] if i >= lag else "",
                *predictions,
                x["client_ms"],
                y["client_ms"],
                x["source_index"],
                x["source_time_s"],
                x["jpeg_sha256"],
                *([label["truth"], i - lag if i >= lag else ""] if lag else []),
            ]
        )
    buf.seek(0)
    report = compare(buf, allow_no_reset=True)
    report.update(
        mode="control" if control else "optimization",
        arms=arms,
        model=a["model"],
        sampling=sampling,
        coverage=arms["candidate"]["coverage"],
        task=task,
        unscored_prefix=lag,
        limits=dict(min_accuracy=min_accuracy, max_first_ms=max_first_ms),
    )
    if control:
        report["repeatability"] = repeatability(report, left, right)
    report["recommendation"] = decision(report)
    out.mkdir(parents=True, exist_ok=False)
    (out / "paired.csv").write_text(buf.getvalue())
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, arm in arms.items():
        for warning in arm["coverage"]["warnings"]:
            print(f"WARNING: {name}: {warning}", file=sys.stderr)
        stats = report["all"][name]
        warm = report.get("other_warm", {}).get(name, {}).get("p50_ms")
        quality = ", ".join(
            f"{key}={report[key][name]['accuracy']:.2%}"
            for key in ("all", "first_eight", "history_changes")
            if key in report
        )
        median = f"{warm:.3f}" if warm is not None else "unavailable"
        print(
            f"{name} W={arm['window']}: accuracy {quality}, misses={stats['fn']}, false alarms={stats['fp']}, "
            f"warm p50={median} ms, overall p95={stats['p95_ms']} ms, "
            f"worst first reply after reset={arm['max_first_ms']} ms, "
            f"complete resets={arm['coverage']['complete_windows']}/{arm['coverage']['resets']}"
        )
    if control:
        stats = report["repeatability"]
        print(
            f"Control ({task}): {stats['disagreements']}/{report['all']['n']} predictions differ "
            f"({stats['disagreement_rate']:.2%}), repeat minus baseline p50 {stats['p50_delta_ms']:+.3f} ms, "
            f"p95 {stats['p95_delta_ms']:+.3f} ms, median absolute paired difference "
            f"{stats['median_abs_delta_ms']:.3f} ms."
        )
        if not stats["matched_resets"]:
            print(
                "WARNING: Reset timing differs. Check each run's boundaries before attributing variation.",
                file=sys.stderr,
            )
    else:
        print(report["recommendation"])
    return report


def main():
    # The shell runner validates its arguments before touching Docker.
    check_only = sys.argv[1:2] == ["--check-options"]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--task",
        choices=tuple(TASK_CONFIGS),
        help="Check the task recorded by replay, or set it for untagged custom traces",
    )
    parser.add_argument(
        "--control", action="store_true", help="Compare two identical settings without a recommendation"
    )
    parser.add_argument("--min-accuracy", type=float, help="Required accuracy fraction in each quality slice")
    parser.add_argument(
        "--max-first-ms", type=float, help="Deadline for each first reply after a reset in milliseconds"
    )
    if not check_only:
        parser.add_argument("--baseline", type=Path, required=True)
        parser.add_argument("--candidate", type=Path, required=True)
        parser.add_argument("--labels", type=Path, default=ASSETS / "ring.csv")
        parser.add_argument("--log", type=Path, required=True)
        parser.add_argument(
            "--expect-probe", type=int, help="Require an instrumented idle reset after this index in both runs"
        )
        parser.add_argument("--out", type=Path, required=True, help="New directory for paired.csv and report.json")
    args = parser.parse_args(sys.argv[2:] if check_only else None)
    try:
        if check_only:
            validate_limits(args.min_accuracy, args.max_first_ms)
            print(args.task or "current", 4 if args.control else 2)
        else:
            score(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

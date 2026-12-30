#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Summarize recorded streams, or inspect ModelOpt bench artifacts without mixing definitions."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from measure import METHODS, text, validate_identity


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def acceptance(run):
    """Sum matched per-engine deltas only, never absolute snapshots."""
    before, after = run.get("before"), run.get("after")
    if not before or not after:
        return {"counter_status": "missing"}
    if before.keys() != after.keys():
        return {"counter_status": "changed series"}
    counts = dict.fromkeys(("drafts", "draft_tokens", "accepted_tokens"), 0)
    for labels in before:
        for key in counts:
            start, end = before[labels].get(key), after[labels].get(key)
            if type(start) is not int or type(end) is not int or start < 0:
                return {"counter_status": "missing or invalid"}
            if end < start:
                return {"counter_status": "counter reset"}
            counts[key] += end - start
    drafts, proposed, accepted = counts["drafts"], counts["draft_tokens"], counts["accepted_tokens"]
    if run["method"] == "none" and any(counts.values()):
        return {"counter_status": "unexpected draft activity", **counts}
    if accepted > proposed or proposed > run["length"] * drafts:
        return {"counter_status": "inconsistent", **counts}
    if not drafts or not proposed:
        return {"counter_status": "zero denominator", **counts}
    return {"counter_status": "ok", **counts, "al": 1 + accepted / drafts, "ar": accepted / proposed}


def passes(row):
    expected, answer = row["expected"], row["answer"]
    match row.get("check", "contains"):
        case "contains":
            return expected.casefold() in answer.casefold()
        case "exact":
            return expected == answer
        case "number":
            return bool(re.search(rf"(?<![\w.+-])(?<!\d,){re.escape(expected)}(?!\w|[.,]\d)", answer))
        case "json":
            reference = json.loads(expected)
            try:
                return json.loads(answer) == reference
            except json.JSONDecodeError:
                return False
        case _:
            raise ValueError(f"Unknown answer check for {row['id']}")


def summarize(run):
    method, config = run["method"], run["config"]
    length = run["length"]
    if method not in METHODS or type(length) is not int or (length != 0 if method == "none" else length < 1):
        raise ValueError("Invalid method or proposal length")
    validate_identity(method, run["identity"])
    for key in ("repeat", "warmup", "max_tokens", "concurrency"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"Invalid {key}")
    if not text(config.get("prompts_sha256")) or type(config.get("seed")) is not int:
        raise ValueError("Missing input digest or seed")
    if config.get("temperature") != 0 or config.get("top_p") != 1:
        raise ValueError("Expected greedy sampling")
    rows, warmups = run["requests"], run["warmup_requests"]
    if not rows or not number(run["wall_s"]):
        raise ValueError("Expected measured requests and positive wall time")
    order = [(r["id"], r["modality"], r.get("expected"), r.get("check")) for r in rows]
    for key, modality, expected, _ in order:
        if not text(key) or modality not in ("text", "image", "video") or (expected is not None and not text(expected)):
            raise ValueError("Invalid request id, modality or expectation")
    count = config.get("requests_per_pass", len(rows) // config["repeat"])
    unique = config.get("unique_prompts", count)
    if (
        type(count) is not int
        or type(unique) is not int
        or not 1 <= unique <= count
        or count * config["repeat"] != len(rows)
        or count < config["concurrency"]
    ):
        raise ValueError("Invalid workload or too few requests per pass for the requested concurrency")
    prompts = order[:count]
    if (
        len({p[0] for p in prompts[:unique]}) != unique
        or order != prompts * config["repeat"]
        or any(p != prompts[i % unique] for i, p in enumerate(prompts))
    ):
        raise ValueError("Incomplete or inconsistent prompt repeats")
    peaks = run.get("pass_peak_concurrency")
    if peaks is not None and (
        len(peaks) != config["repeat"] or any(type(p) is not int or not 1 <= p <= config["concurrency"] for p in peaks)
    ):
        raise ValueError("Invalid measured client concurrency")
    if [r["id"] for r in warmups] != [p[0] for p in prompts] * config["warmup"]:
        raise ValueError("Warmup and measurement do not cover the same prompts")
    for row in rows + warmups:
        if "error" not in row and not (
            text(row.get("answer"))
            and type(row.get("tokens")) is int
            and 0 < row["tokens"] <= config["max_tokens"]
            and row.get("finish_reason") in ("stop", "length")
        ):
            raise ValueError("Invalid answer, completion token count or finish reason")
    good = [r for r in rows if "error" not in r]
    # A baseline that varies on its own cannot establish a deterministic reference.
    answers = {}
    for row in good:
        answers.setdefault(row["id"], set()).add((row["answer"], row["finish_reason"]))
    scored = [r for r in good if r.get("expected")]
    failures = [r["id"] for r in scored if not passes(r)]
    tokens = sum(r["tokens"] for r in good)
    result = {
        "method": method,
        "identity": run["identity"],
        "config": config,
        "length": run["length"],
        "requests": len(rows),
        "requests_per_pass": count,
        "unique_prompts": unique,
        "peak_client_concurrency": max(peaks) if peaks else None,
        "load_reached": min(peaks) == config["concurrency"] if peaks else None,
        "errors": len(rows) - len(good),
        "warmup_errors": sum("error" in r for r in warmups),
        "truncated": sum(r["finish_reason"] == "length" for r in good),
        "tokens": tokens,
        "wall_s": run["wall_s"],
        "tps": tokens / run["wall_s"] if tokens else None,
        "requests_per_s": len(good) / run["wall_s"],
        "scored": len(scored),
        "quality": 1 - len(failures) / len(scored) if scored else None,
        "failed_checks": sorted(set(failures)),
        "variable_answer_ids": sorted(key for key, values in answers.items() if len(values) > 1),
        "al": None,
        "ar": None,
        "draft_ms": None,
        **acceptance(run),
    }
    for key in ("ttft_ms", "tpot_ms", "elapsed_s"):
        values = sorted(r[key] for r in good if number(r.get(key)))
        result[key] = statistics.mean(values) if values else None
        result["p50_" + key] = statistics.median(values) if values else None
        result["p95_" + key] = values[math.ceil(0.95 * len(values)) - 1] if values else None
    # Concurrent requests share the clock and counters; only isolated slices have their own TPS and AL.
    result["by_modality"] = {}
    for kind in sorted({row["modality"] for row in rows}):
        subset = [row for row in good if row["modality"] == kind]
        times = [r["elapsed_s"] for r in subset if number(r.get("elapsed_s"))]
        result["by_modality"][kind] = {
            "completed": len(subset),
            "tokens": sum(row["tokens"] for row in subset),
            "median_latency_s": statistics.median(times) if times else None,
        }
    if "pass_wall_s" in run and not result["errors"]:
        times = run["pass_wall_s"]
        if len(times) != config["repeat"] or not all(map(number, times)) or not math.isclose(sum(times), run["wall_s"]):
            raise ValueError("Inconsistent measured pass times")
        n = len(prompts)
        rates = [sum(r["tokens"] for r in rows[i * n : (i + 1) * n]) / seconds for i, seconds in enumerate(times)]
        result["pass_tps"] = rates
        result["pass_tps_stdev"] = statistics.stdev(rates) if len(rates) > 1 else None
    return result


def compare(base, candidate, runs, summaries):
    # Keep `comparable` for older consumers. Neither flag is a correctness verdict.
    comparison = {
        "candidate": candidate,
        "comparable": False,
        "performance_comparable": False,
        "quality_status": "not_compared",
        "speedup": None,
        "exact_match": None,
    }
    if base is None:
        return {**comparison, "reason": "missing target-only baseline"}
    left, right = summaries[base], summaries[candidate]
    if any(r["errors"] or r["warmup_errors"] for r in (left, right)):
        return {**comparison, "reason": "request errors"}
    if any(r["load_reached"] is False for r in (left, right)):
        return {**comparison, "reason": "requested client concurrency not reached in every pass"}
    if left["counter_status"] == "unexpected draft activity":
        return {**comparison, "reason": left["counter_status"]}
    # Served aliases may differ. Target revisions and all other declared controls must match.
    mismatch = []
    for field, excluded in (("config", set()), ("identity", {"draft", "draft_precision", "model"})):
        a, b = left[field], right[field]
        mismatch.extend(sorted(k for k in (a.keys() | b.keys()) - excluded if k not in a or k not in b or a[k] != b[k]))
    if mismatch:
        return {**comparison, "reason": "mismatch: " + ", ".join(mismatch)}
    a, b = runs[base]["requests"], runs[candidate]["requests"]
    if len(a) != len(b) or any(
        x.get(k) != y.get(k) for x, y in zip(a, b) for k in ("id", "modality", "expected", "check", "prompt_tokens")
    ):
        return {**comparison, "reason": "request mismatch"}
    matches = [x["answer"] == y["answer"] and x["finish_reason"] == y["finish_reason"] for x, y in zip(a, b)]
    regressions = sorted({x["id"] for x, y in zip(a, b) if x.get("expected") and passes(x) and not passes(y)})
    if regressions:
        quality = "regression"
    elif left["failed_checks"] or right["failed_checks"]:
        quality = "failed_checks"
    elif left["truncated"] or right["truncated"]:
        quality = "truncated"
    elif not right["scored"]:
        quality = "unscored"
    elif right["scored"] < len(b):
        quality = "partially_scored"
    else:
        quality = "checks_passed"
    if quality != "checks_passed" or not all(matches) or left["variable_answer_ids"] or right["variable_answer_ids"]:
        decision = "Hold: review changed answers, failed checks or truncation before using the timing."
        if quality in {"unscored", "partially_scored"}:
            decision = "Hold: manually check unlabeled and changed answers. Output agreement is not accuracy."
    elif right["counter_status"] != "ok":
        decision = "Check engine activity: no reliable acceptance window."
    elif right["tps"] <= left["tps"]:
        decision = "Keep target-only for throughput at this load unless repeated trials change the result."
    else:
        decision = "Retest this candidate on held-out tasks and at production load before rollout."
    return {
        **comparison,
        "comparable": True,
        "performance_comparable": True,
        "quality_status": quality,
        "speedup": right["tps"] / left["tps"],
        "exact_match": statistics.mean(matches),
        "changed_ids": sorted({row["id"] for row, match in zip(a, matches) if not match}),
        "regressions": regressions,
        "recommendation": decision,
    }


def modelopt(directory):
    """Keep appended bench runs distinct. Never pair independent files by array index."""
    result = {"source": str(directory), "timing": [], "turn_weighted_al": [], "draft_ms": None}
    for name in ("timing", "acceptance_rate"):
        path = directory / (name + ".json")
        if not path.exists():
            continue
        records = json.loads(path.read_text())
        for record in records if isinstance(records, list) else [records]:
            if name == "timing":
                tps = record["Output TPS"]
                if not number(tps):
                    raise ValueError(f"Invalid Output TPS in {path}")
                timing = {"tps": tps}
                for field, key in (("TTFT Time", "ttft_ms"), ("Request Generation Step Time", "step_ms")):
                    mean = record.get(field, {}).get("mean")
                    timing[key] = float(mean) * 1000 if mean is not None else None
                result["timing"].append(timing)
            else:
                al = record["Average_AL"]
                if not number(al):
                    raise ValueError(f"Invalid Average_AL in {path}")
                result["turn_weighted_al"].append(al)
    if not result["timing"] and not result["turn_weighted_al"]:
        raise ValueError(f"No ModelOpt timing or acceptance records in {directory}")
    return result


def fmt(value):
    return "unavailable" if value is None else f"{value:.4g}"


def report(out, runs, imports=(), notes=(), strict_quality=False):
    if not runs and not imports:
        raise ValueError("No measurements")
    summaries = [summarize(run) for run in runs]
    bases = [i for i, row in enumerate(summaries) if row["method"] == "none"]
    if len(bases) > 1:
        raise ValueError("Supply at most one target-only baseline")
    comparisons = [compare(bases[0] if bases else None, i, runs, summaries) for i in range(len(runs)) if i not in bases]
    lines = ["# Speculative decoding", "", *notes, "Draft-only time: unavailable.", ""]
    if summaries:
        lines.extend(["Client wall-clock output TPS; mean stream timings. AL and AR use vLLM counter deltas.", ""])
    for i, row in enumerate(summaries):
        completed = ", ".join(f"{k}: {v['completed']}" for k, v in row["by_modality"].items())
        lines.extend(
            [
                f"## Run {i}: {row['method']} (proposal cap {row['length']})",
                f"- Requests: {row['requests']}; errors: {row['errors']}; warmup errors: {row['warmup_errors']}; capped: {row['truncated']}",
                f"- Output TPS: {fmt(row['tps'])}; TTFT (ms): {fmt(row['ttft_ms'])}; TPOT (ms): {fmt(row['tpot_ms'])}",
                f"- Pass TPS sample stddev: {fmt(row.get('pass_tps_stdev'))}; requests/pass: {row['requests_per_pass']}; "
                f"unique prompt IDs: {row['unique_prompts']}",
                f"- Client concurrency requested: {row['config']['concurrency']}; "
                f"measured peak: {fmt(row['peak_client_concurrency'])}; "
                f"server max sequences: {fmt(row['identity'].get('max_num_seqs'))}",
                f"- Completed by modality: {completed}",
                f"- AL: {fmt(row['al'])}; AR: {fmt(row['ar'])}; counters: {row['counter_status']}",
                f"- Answer check pass rate: {fmt(row['quality'])} ({row['scored']} scored); failed IDs: {row['failed_checks']}",
                f"- Answer or finish reason varied within this run: {row['variable_answer_ids']}",
                "",
            ]
        )
    if summaries:
        lines.extend(
            [
                "## Comparisons",
                "",
                "Performance comparability does not imply answer accuracy. "
                "Numerical differences can change greedy output; inspect task checks separately.",
                "",
            ]
        )
        if not comparisons:
            lines.append("No candidate supplied; speedup unavailable.")
    for item in comparisons:
        detail = (
            f"quality: {item['quality_status']}; {fmt(item['speedup'])}x output TPS; "
            f"exact answer + finish agreement: {fmt(item['exact_match'])}"
        )
        lines.append(
            f"- Run {item['candidate']} vs none: "
            + (detail if item["comparable"] else f"not comparable: {item['reason']}")
        )
        if item["comparable"]:
            lines.append("  " + item["recommendation"])
            if item["changed_ids"]:
                lines.append("  Changed answers or finish reasons: " + ", ".join(item["changed_ids"]))
            if item["regressions"]:
                lines.append("  Lost expected matches: " + ", ".join(item["regressions"]))
    for entry in imports:
        lines.extend(
            ["", f"## ModelOpt: {entry['source']}", "Independent records; not compared to vLLM counter deltas."]
        )
        for timing in entry["timing"]:
            lines.append(
                f"- Output TPS: {fmt(timing['tps'])}; TTFT (ms): {fmt(timing['ttft_ms'])}; "
                f"generation step (ms, not TPOT or draft latency): {fmt(timing['step_ms'])}"
            )
        lines.append(f"- Turn-weighted Average_AL: {entry['turn_weighted_al'] or 'unavailable'}")
    summary = {"notes": notes, "runs": summaries, "comparisons": comparisons, "modelopt": imports}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(out / "report.md")
    if strict_quality and any(r["failed_checks"] or r["truncated"] for r in summaries):
        raise SystemExit("Strict quality check failed; inspect report.md before interpreting timing")
    return all(c["comparable"] for c in comparisons) and not any(r["errors"] or r["warmup_errors"] for r in summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[], help="Raw run files or a fixture containing runs")
    parser.add_argument("--modelopt", type=Path, nargs="+", default=[], help="Bench output directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict-quality", action="store_true", help="Exit nonzero on failed checks or truncation")
    args = parser.parse_args()
    runs = []
    notes = []
    for path in args.input:
        data = json.loads(path.read_text())
        if text(data.get("description")):
            notes.append(data["description"])
        runs.extend(data.get("runs", [data]))
    report(args.out, runs, [modelopt(directory) for directory in args.modelopt], notes, args.strict_quality)
    if any("error" in row for run in runs for row in run["requests"] + run["warmup_requests"]):
        raise SystemExit("Request errors; inspect report.md")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise SystemExit(f"Invalid input: {exc}") from exc

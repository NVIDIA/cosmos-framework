#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compare recipe latency and user-defined metrics; select only by an explicit policy."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any


def object_value(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object")
    return value


def list_value(value: Any, where: str, *, nonempty: bool = False) -> list[Any]:
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{where}: expected {'a nonempty' if nonempty else 'a'} list")
    return value


def required(row: dict[str, Any], key: str, where: str) -> Any:
    if key not in row:
        raise ValueError(f"{where}.{key}: required field is missing")
    return row[key]


def text_value(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a nonempty string")
    return value


def finite_number(value: Any, where: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{where}: number is too large") from error
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{where}: must be finite{' and positive' if positive else ''}")
    return result


def check_hash(value: Any, where: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{where}: expected a lowercase SHA-256 hex digest")
    return value


def choice(value: Any, allowed: tuple[str, ...], where: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{where}: expected one of {', '.join(allowed)}")
    return value


def scalar(value: Any, where: str) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return text_value(value, where)
    finite_number(value, where)
    return value


def same_scalar(left: Any, right: Any) -> bool:
    # Do not confuse a Boolean switch with a numeric value such as 0 or 1.
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def search_space(value: Any) -> dict[str, list[Any]]:
    value = object_value(value, "records.search_space")
    if not value:
        raise ValueError("records.search_space: provide at least one tunable parameter")
    for name, values in value.items():
        text_value(name, "records.search_space parameter name")
        where = f"records.search_space.{name}"
        values = list_value(values, where, nonempty=True)
        for i, item in enumerate(values):
            scalar(item, f"{where}[{i}]")
            if any(same_scalar(item, other) for other in values[:i]):
                raise ValueError(f"{where}: duplicate parameter choice")
    return value


def parameters(value: Any, space: dict[str, list[Any]], where: str, *, baseline: bool = False) -> dict[str, Any]:
    value = object_value(value, where)
    if set(value) != set(space):
        raise ValueError(f"{where}: keys must match search_space; freeze other settings in the manifest")
    for name, item in value.items():
        scalar(item, f"{where}.{name}")
        if not baseline and not any(same_scalar(item, option) for option in space[name]):
            raise ValueError(f"{where}.{name}: outside the declared search space")
    return value


def metric_definitions(value: Any) -> dict[str, dict[str, Any]]:
    value = object_value(value, "records.metric_definitions")
    if not value:
        raise ValueError("records.metric_definitions: provide at least one metric")
    for name, definition in value.items():
        text_value(name, "records.metric_definitions metric name")
        where = f"records.metric_definitions.{name}"
        definition = object_value(definition, where)
        for key in ("implementation", "version", "preprocessing", "units"):
            text_value(required(definition, key, where), f"{where}.{key}")
        for key, options in (
            ("direction", ("min", "max")),
            ("target", ("baseline", "ground_truth", "input", "none")),
            ("aggregation", ("mean", "median", "worst")),
        ):
            choice(required(definition, key, where), options, f"{where}.{key}")
        if "valid_range" in definition:
            bounds = list_value(definition["valid_range"], f"{where}.valid_range")
            if len(bounds) != 2:
                raise ValueError(f"{where}.valid_range: expected [minimum, maximum]")
            low, high = [finite_number(v, f"{where}.valid_range[{i}]") for i, v in enumerate(bounds)]
            if low > high:
                raise ValueError(f"{where}.valid_range: minimum exceeds maximum")
    return value


def index_samples(
    value: Any, expected: set[str], fingerprint: str, where: str
) -> dict[str, tuple[dict[str, Any], str]]:
    result = {}
    for index, item in enumerate(list_value(value, where)):
        location = f"{where}[{index}]"
        sample = object_value(item, location)
        sample_id = text_value(required(sample, "sample_id", location), f"{location}.sample_id")
        if sample_id not in expected or sample_id in result:
            raise ValueError(f"{location}.sample_id: unknown or duplicate sample {sample_id!r}")
        if required(sample, "fingerprint", location) != fingerprint:
            raise ValueError(f"{location}.fingerprint: changed experiment fingerprint")
        check_hash(required(sample, "sha256", location), f"{location}.sha256")
        result[sample_id] = sample, location
    return result


def timings(sample: dict[str, Any], where: str) -> list[float]:
    values = list_value(required(sample, "seconds", where), f"{where}.seconds", nonempty=True)
    return [finite_number(v, f"{where}.seconds[{i}]", positive=True) for i, v in enumerate(values)]


def targets(sample: dict[str, Any], definitions: dict[str, dict[str, Any]], where: str) -> dict[str, Any]:
    value = object_value(required(sample, "targets", where), f"{where}.targets")
    if set(value) != set(definitions):
        raise ValueError(f"{where}.targets: keys must match metric_definitions")
    for name, definition in definitions.items():
        location = f"{where}.targets.{name}"
        if definition["target"] == "none":
            if value[name] is not None:
                raise ValueError(f"{location}: a reference-free metric requires null")
        else:
            check_hash(value[name], location)
            if definition["target"] == "baseline" and value[name] != sample["sha256"]:
                raise ValueError(f"{location}: must identify the generated baseline")
    return value


def scores(
    value: Any, definitions: dict[str, dict[str, Any]], expected_targets: dict[str, Any], artifact_hash: str, where: str
) -> dict[str, float]:
    value = object_value(value, where)
    if set(value) != set(definitions):
        raise ValueError(f"{where}: keys must match metric_definitions; missing scores cannot be zero-filled")
    result = {}
    for name, definition in definitions.items():
        location = f"{where}.{name}"
        item = object_value(value[name], location)
        if required(item, "candidate_sha256", location) != artifact_hash:
            raise ValueError(f"{location}.candidate_sha256: wrong scored artifact")
        if required(item, "target_sha256", location) != expected_targets[name]:
            raise ValueError(f"{location}.target_sha256: wrong metric target")
        number = finite_number(required(item, "value", location), f"{location}.value")
        if "valid_range" in definition and not definition["valid_range"][0] <= number <= definition["valid_range"][1]:
            raise ValueError(f"{location}.value: outside the metric's declared valid_range")
        result[name] = number
    return result


def review_status(value: Any, reference_hash: str, candidate_hash: str, varied: bool, where: str) -> dict[str, Any]:
    if value is None:
        return {"status": "pending"}
    value = object_value(value, where)
    status = choice(required(value, "status", where), ("pending", "pass", "fail"), f"{where}.status")
    if status == "pending":
        return {"status": status}
    for key, expected_hash in (("reference_sha256", reference_hash), ("candidate_sha256", candidate_hash)):
        if required(value, key, where) != expected_hash:
            raise ValueError(f"{where}.{key}: visual review belongs to a different artifact")
    reviewer = text_value(required(value, "reviewer", where), f"{where}.reviewer")
    notes = text_value(required(value, "notes", where), f"{where}.notes")
    acknowledged = value.get("repeat_variation_acknowledged", False)
    if not isinstance(acknowledged, bool):
        raise ValueError(f"{where}.repeat_variation_acknowledged: expected a boolean")
    return {
        "status": "repeat_review_pending" if status == "pass" and varied and not acknowledged else status,
        "reviewer": reviewer,
        "notes": notes,
        "repeat_variation_acknowledged": acknowledged,
    }


def aggregate(values: list[float], definition: dict[str, Any]) -> float:
    if definition["aggregation"] == "mean":
        return statistics.mean(values)
    if definition["aggregation"] == "median":
        return statistics.median(values)
    return max(values) if definition["direction"] == "min" else min(values)


def selection_policy(value: Any, definitions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    where = "records.selection"
    value = object_value(value, where)
    policy = choice(
        required(value, "policy", where),
        ("explore", "fastest_feasible", "best_metric", "user_choice"),
        f"{where}.policy",
    )
    allowed = {"policy", "rationale", "constraints", "max_seconds"}
    allowed |= {"best_metric": {"metric"}, "user_choice": {"candidate_id"}}.get(policy, set())
    if set(value) - allowed:
        raise ValueError(f"{where}: unknown fields {sorted(set(value) - allowed)}")
    if policy != "explore":
        text_value(required(value, "rationale", where), f"{where}.rationale")
    constraints = object_value(value.get("constraints", {}), f"{where}.constraints")
    for name, constraint in constraints.items():
        location = f"{where}.constraints.{name}"
        if name not in definitions:
            raise ValueError(f"{location}: unknown metric")
        constraint = object_value(constraint, location)
        if set(constraint) - {"min", "max", "scope"} or not (set(constraint) & {"min", "max"}):
            raise ValueError(f"{location}: supply min and/or max, with optional scope")
        choice(constraint.get("scope", "aggregate"), ("aggregate", "each_case"), f"{location}.scope")
        for bound in ("min", "max"):
            if bound in constraint:
                finite_number(constraint[bound], f"{location}.{bound}")
        if constraint.get("min", -math.inf) > constraint.get("max", math.inf):
            raise ValueError(f"{location}: minimum exceeds maximum")
    if "max_seconds" in value:
        finite_number(value["max_seconds"], f"{where}.max_seconds", positive=True)
    if policy == "fastest_feasible" and not constraints:
        raise ValueError(f"{where}: fastest_feasible requires an explicit metric constraint")
    if policy == "best_metric":
        name = text_value(required(value, "metric", where), f"{where}.metric")
        if name not in definitions:
            raise ValueError(f"{where}.metric: unknown metric")
    if policy == "user_choice":
        text_value(required(value, "candidate_id", where), f"{where}.candidate_id")
    return value


def rank(records: Any) -> dict[str, Any]:
    records = object_value(records, "records")
    if type(records.get("schema_version")) is not int or records["schema_version"] != 3:
        raise ValueError("records.schema_version: expected 3; migrate metric definitions and selection explicitly")
    use_case = text_value(required(records, "use_case", "records"), "records.use_case")
    fingerprint = check_hash(required(records, "fingerprint", "records"), "records.fingerprint")
    timing_scope = text_value(required(records, "timing_scope", "records"), "records.timing_scope")
    definitions = metric_definitions(required(records, "metric_definitions", "records"))
    space = search_space(required(records, "search_space", "records"))
    selection = selection_policy(records.get("selection", {"policy": "explore"}), definitions)
    sample_ids = list_value(required(records, "expected_samples", "records"), "records.expected_samples", nonempty=True)
    for index, sample_id in enumerate(sample_ids):
        text_value(sample_id, f"records.expected_samples[{index}]")
    expected = set(sample_ids)
    if len(expected) != len(sample_ids):
        raise ValueError("records.expected_samples: duplicate sample IDs")
    reference = object_value(required(records, "reference", "records"), "records.reference")
    reference_params = parameters(
        required(reference, "parameters", "records.reference"), space, "records.reference.parameters", baseline=True
    )
    references = index_samples(
        required(reference, "samples", "records.reference"), expected, fingerprint, "records.reference.samples"
    )
    if set(references) != expected:
        raise ValueError(f"records.reference.samples: missing reference cases {sorted(expected - set(references))}")
    reference_times, target_map, observations, baseline_scores = {}, {}, {}, {}
    for sample_id, (sample, where) in references.items():
        target_map[sample_id] = targets(sample, definitions, where)
        baseline_scores[sample_id] = scores(
            required(sample, "metrics", where), definitions, target_map[sample_id], sample["sha256"], f"{where}.metrics"
        )
        seconds = timings(sample, where)
        repeats = list_value(required(sample, "repeats", where), f"{where}.repeats", nonempty=True)
        if len(repeats) != len(seconds):
            raise ValueError(f"{where}.repeats: need one scored artifact per warm repeat timing")
        measured, hashes = [], []
        for i, repeat in enumerate(repeats):
            location = f"{where}.repeats[{i}]"
            repeat = object_value(repeat, location)
            repeat_hash = check_hash(required(repeat, "sha256", location), f"{location}.sha256")
            hashes.append(repeat_hash)
            measured.append(
                scores(
                    required(repeat, "metrics", location),
                    definitions,
                    target_map[sample_id],
                    repeat_hash,
                    f"{location}.metrics",
                )
            )
        reference_times[sample_id] = statistics.median(seconds)
        observations[sample_id] = {
            "scores": measured,
            "artifact_hashes": hashes,
            "repeat_count": len(repeats),
            "scores_changed": any(item != baseline_scores[sample_id] for item in measured),
            "artifact_changed": any(h != sample["sha256"] for h in hashes),
        }
        observations[sample_id]["varied"] = (
            observations[sample_id]["scores_changed"] or observations[sample_id]["artifact_changed"]
        )
    reference_seconds = statistics.mean(reference_times.values())

    def summarize(
        candidate_id: str, params: dict[str, Any], samples: dict[str, tuple[dict[str, Any], str]]
    ) -> dict[str, Any]:
        measurements = []
        for sample_id, (sample, location) in samples.items():
            values = scores(
                required(sample, "metrics", location),
                definitions,
                target_map[sample_id],
                sample["sha256"],
                f"{location}.metrics",
            )
            seconds = timings(sample, location)
            review = review_status(
                sample.get("visual_review"),
                references[sample_id][0]["sha256"],
                sample["sha256"],
                observations[sample_id]["varied"],
                f"{location}.visual_review",
            )
            measurements.append(
                {
                    "sample_id": sample_id,
                    "metrics": values,
                    "seconds": statistics.median(seconds),
                    "timing_observations": seconds,
                    "visual_review": review,
                }
            )
        return {
            "id": candidate_id,
            "parameters": params,
            "metrics": {
                name: aggregate([s["metrics"][name] for s in measurements], definition)
                for name, definition in definitions.items()
            },
            "seconds": statistics.mean(s["seconds"] for s in measurements),
            "samples": measurements,
            "visual_review_passed": all(s["visual_review"]["status"] == "pass" for s in measurements),
        }

    baseline = summarize("baseline", reference_params, references)
    baseline["speedup"] = 1.0
    rows, excluded = [], []
    candidate_ids = {"baseline"}
    for index, candidate in enumerate(list_value(required(records, "candidates", "records"), "records.candidates")):
        where = f"records.candidates[{index}]"
        candidate = object_value(candidate, where)
        candidate_id = text_value(required(candidate, "id", where), f"{where}.id")
        if candidate_id in candidate_ids:
            raise ValueError(f"{where}.id: duplicate or reserved candidate ID {candidate_id!r}")
        candidate_ids.add(candidate_id)
        params = parameters(required(candidate, "parameters", where), space, f"{where}.parameters")
        samples = index_samples(required(candidate, "samples", where), expected, fingerprint, f"{where}.samples")
        # Validate available measurements even when coverage is incomplete.
        row = summarize(candidate_id, params, samples) if samples else None
        if set(samples) != expected:
            excluded.append(
                {
                    "id": candidate_id,
                    "completed_samples": len(samples),
                    "missing_samples": sorted(expected - set(samples)),
                }
            )
            continue
        row["speedup"] = reference_seconds / row["seconds"]
        rows.append(row)
    all_rows = sorted([baseline, *rows], key=lambda row: (row["seconds"], row["id"]))

    def objectives(row: dict[str, Any]) -> list[float]:
        return [
            row["seconds"],
            *[
                row["metrics"][name] * (1 if definition["direction"] == "min" else -1)
                for name, definition in definitions.items()
            ],
        ]

    def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
        pairs = list(zip(objectives(left), objectives(right)))
        return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)

    def feasible(row: dict[str, Any]) -> bool:
        if row["seconds"] > selection.get("max_seconds", math.inf):
            return False
        for name, constraint in selection.get("constraints", {}).items():
            values = (
                [s["metrics"][name] for s in row["samples"]]
                if constraint.get("scope") == "each_case"
                else [row["metrics"][name]]
            )
            if any(not constraint.get("min", -math.inf) <= v <= constraint.get("max", math.inf) for v in values):
                return False
        return True

    eligible = [row for row in all_rows if feasible(row)]
    policy = selection["policy"]
    if policy == "user_choice":
        if selection["candidate_id"] not in candidate_ids:
            raise ValueError("records.selection.candidate_id: unknown candidate")
        eligible_selection = [row for row in eligible if row["id"] == selection["candidate_id"]]
    elif policy == "best_metric":
        name = selection["metric"]
        sign = 1 if definitions[name]["direction"] == "min" else -1
        eligible_selection = sorted(eligible, key=lambda row: (sign * row["metrics"][name], row["seconds"], row["id"]))
    else:
        eligible_selection = eligible if policy == "fastest_feasible" else []
    reviewed = [row for row in eligible_selection if row["visual_review_passed"]]
    warnings = []
    if policy == "explore":
        warnings.append("Exploration only: choose a trade-off or an explicit selection policy before recommending.")
    if any(item["varied"] for item in observations.values()):
        warnings.append(
            "Baseline scores or artifact bytes differ across repeats. Inspect the variation (including encoding) "
            "and acknowledge it in visual review. These observations are not confidence bounds."
        )
    if any(len(sample["timing_observations"]) == 1 for row in all_rows for sample in row["samples"]):
        warnings.append(
            "Some cases have one warm timing; speedups are observations, not statistical latency estimates."
        )
    for name in definitions:
        if len(rows) > 1 and len({row["metrics"][name] for row in rows}) == 1:
            warnings.append(
                f"Metric {name!r} is flat across complete candidates; check sensitivity to intended behavior."
            )
    return {
        "schema_version": 3,
        "fingerprint": fingerprint,
        "use_case": use_case,
        "scope": "Only the supplied cases, seeds, model, and runtime were tested.",
        "timing_scope": timing_scope,
        "timing_aggregation": "mean of per-case median warm times",
        "metric_definitions": definitions,
        "search_space": space,
        "selection": selection,
        "expected_samples": sample_ids,
        "baseline": baseline,
        "repeat_observations": observations,
        "frontier_ids": [row["id"] for row in all_rows if not any(dominates(other, row) for other in all_rows)],
        "eligible_ids": [row["id"] for row in eligible],
        "shortlisted_id": eligible_selection[0]["id"] if eligible_selection else None,
        "recommended_id": reviewed[0]["id"] if reviewed else None,
        "candidates": sorted(rows, key=lambda row: (row["seconds"], row["id"])),
        "excluded": excluded,
        "complete_candidates": len(rows),
        "planned_candidates": len(candidate_ids) - 1,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    destinations = [args.output] + ([args.csv] if args.csv else [])
    if any(path.resolve() == args.records.resolve() for path in destinations):
        parser.error("Output paths cannot overwrite the records input")
    if len({path.resolve() for path in destinations}) != len(destinations):
        parser.error("JSON and CSV outputs require different paths")
    try:
        result = rank(json.loads(args.records.read_text()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", newline="") as stream:
                names = list(result["metric_definitions"])
                fields = [
                    "id",
                    "parameters",
                    "seconds",
                    "speedup",
                    "visual_review_passed",
                    *[f"metric:{n}" for n in names],
                ]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in [result["baseline"], *result["candidates"]]:
                    writer.writerow(
                        {
                            "id": row["id"],
                            "parameters": json.dumps(row["parameters"], sort_keys=True),
                            "seconds": row["seconds"],
                            "speedup": row["speedup"],
                            "visual_review_passed": row["visual_review_passed"],
                            **{f"metric:{name}": row["metrics"][name] for name in names},
                        }
                    )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("complete_candidates", "planned_candidates", "shortlisted_id", "recommended_id")
            }
        )
    )


if __name__ == "__main__":
    main()

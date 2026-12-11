# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Portable metric/selection and lossless-video tests; no inference or external evaluators required."""

import copy
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

SKILL = Path(__file__).resolve().parents[2]
SCRIPTS = SKILL / "scripts"
sys.path.insert(0, str(SCRIPTS))

from rank_recipes import rank
from video_metrics import compare


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def score(target: str | None, artifact: str, value: float) -> dict:
    return {"target_sha256": target, "candidate_sha256": artifact, "value": value}


def records(cases: int = 2) -> dict:
    fingerprint = digest("frozen-controls-and-metric-contract")
    sample_ids = [f"object@{i}" for i in range(cases)]
    references = []
    for sample_id in sample_ids:
        reference_hash = digest(f"reference/{sample_id}")
        values = {"pixel_mse": score(reference_hash, reference_hash, 0.0)}
        references.append(
            {
                "sample_id": sample_id,
                "fingerprint": fingerprint,
                "sha256": reference_hash,
                "targets": {"pixel_mse": reference_hash},
                "seconds": [300.0],
                "metrics": values,
                "repeats": [{"sha256": reference_hash, "metrics": copy.deepcopy(values)}],
            }
        )
    candidates = []
    for name, steps, mse, seconds in [
        ("closest", 21, 100, 200),
        ("balanced", 19, 120, 150),
        ("fast", 16, 160, 100),
        ("dominated", 20, 130, 160),
    ]:
        samples = []
        for sample_id in sample_ids:
            candidate_hash = digest(f"{name}/{sample_id}")
            samples.append(
                {
                    "sample_id": sample_id,
                    "fingerprint": fingerprint,
                    "sha256": candidate_hash,
                    "seconds": [seconds],
                    "metrics": {"pixel_mse": score(digest(f"reference/{sample_id}"), candidate_hash, mse)},
                }
            )
        candidates.append({"id": name, "parameters": {"steps": steps, "shift": 10}, "samples": samples})
    return {
        "schema_version": 3,
        "use_case": "Small object moves left to right; background remains still.",
        "fingerprint": fingerprint,
        "timing_scope": "warm request including encoding",
        "expected_samples": sample_ids,
        "search_space": {"steps": [16, 19, 20, 21, 33, 35, 40], "shift": [10]},
        "metric_definitions": {
            "pixel_mse": {
                "implementation": "synthetic-fixture",
                "version": "1",
                "preprocessing": "Synthetic aligned RGB24 all-frame MSE",
                "units": "squared RGB24 intensity",
                "direction": "min",
                "target": "baseline",
                "aggregation": "mean",
                "valid_range": [0, 65025],
            }
        },
        "reference": {"parameters": {"steps": 35, "shift": 10}, "samples": references},
        "candidates": candidates,
    }


def choose_fastest(data: dict, limit: float = 125, scope: str = "aggregate") -> None:
    data["selection"] = {
        "policy": "fastest_feasible",
        "constraints": {"pixel_mse": {"max": limit, "scope": scope}},
        "rationale": "Synthetic test criterion, not a Cosmos recommendation.",
    }


def review_all(data: dict, status: str = "pass", acknowledge: bool = False, baseline: bool = False) -> None:
    refs = {sample["sample_id"]: sample["sha256"] for sample in data["reference"]["samples"]}
    for candidate in data["candidates"] + ([data["reference"]] if baseline else []):
        for sample in candidate["samples"]:
            sample["visual_review"] = {
                "status": status,
                "reference_sha256": refs[sample["sample_id"]],
                "candidate_sha256": sample["sha256"],
                "reviewer": "synthetic-test-fixture",
                "notes": "Synthetic fixture review; no claim of inspecting generated model clips.",
                "repeat_variation_acknowledged": acknowledge,
            }


def add_metric(data: dict, target: str = "input", direction: str = "max", aggregation: str = "mean") -> None:
    data["metric_definitions"]["task_score"] = {
        "implementation": "user-evaluator",
        "version": "test-revision",
        "preprocessing": "Synthetic task signal",
        "units": "unitless",
        "direction": direction,
        "target": target,
        "aggregation": aggregation,
        "valid_range": [-1, 1],
    }
    targets = {}
    for sample in data["reference"]["samples"]:
        target_hash = (
            None
            if target == "none"
            else sample["sha256"]
            if target == "baseline"
            else digest(f"{target}/{sample['sample_id']}")
        )
        targets[sample["sample_id"]] = target_hash
        sample["targets"]["task_score"] = target_hash
        sample["metrics"]["task_score"] = score(target_hash, sample["sha256"], -0.5)
        for repeat in sample["repeats"]:
            repeat["metrics"]["task_score"] = score(target_hash, repeat["sha256"], -0.5)
    for candidate, value in zip(data["candidates"], [-0.2, 0.2, -0.1, 0.1]):
        for sample in candidate["samples"]:
            sample["metrics"]["task_score"] = score(targets[sample["sample_id"]], sample["sha256"], value)


def candidate_row(result: dict, candidate_id: str) -> dict:
    return next(row for row in result["candidates"] if row["id"] == candidate_id)


class RankingTests(unittest.TestCase):
    def test_default_exploration_never_recommends_even_with_reviews(self) -> None:
        data = records()
        review_all(data, baseline=True)
        result = rank(data)
        self.assertIsNone(result["shortlisted_id"])
        self.assertIsNone(result["recommended_id"])
        self.assertEqual(result["frontier_ids"], ["fast", "balanced", "closest", "baseline"])

    def test_fixed_limit_is_independent_of_added_near_baseline_candidate(self) -> None:
        data = records()
        choose_fastest(data)
        review_all(data)
        before = rank(data)
        near = copy.deepcopy(data["candidates"][0])
        near.update(id="near-baseline", parameters={"steps": 33, "shift": 10})
        for sample in near["samples"]:
            sample["seconds"] = [285]
            sample["metrics"]["pixel_mse"]["value"] = 1
        data["candidates"].append(near)
        after = rank(data)
        self.assertEqual(before["recommended_id"], "balanced")
        self.assertEqual(after["recommended_id"], "balanced")
        self.assertEqual(before["selection"], after["selection"])
        self.assertEqual(set(before["eligible_ids"]), set(after["eligible_ids"]) - {"near-baseline"})

    def test_explicit_preference_changes_reuse_existing_measurements(self) -> None:
        data = records()
        review_all(data)
        choose_fastest(data)
        self.assertEqual(rank(data)["recommended_id"], "balanced")
        choose_fastest(data, 200)
        self.assertEqual(rank(data)["recommended_id"], "fast")
        data["selection"] = {
            "policy": "user_choice",
            "candidate_id": "closest",
            "rationale": "User prefers the reviewed motion.",
        }
        self.assertEqual(rank(data)["recommended_id"], "closest")

    def test_visual_review_is_required_for_every_case_and_correct_hash(self) -> None:
        data = records()
        choose_fastest(data)
        self.assertEqual(rank(data)["shortlisted_id"], "balanced")
        self.assertIsNone(rank(data)["recommended_id"])
        review_all(data)
        data["candidates"][1]["samples"][1]["visual_review"]["status"] = "pending"
        self.assertEqual(rank(data)["recommended_id"], "closest")
        data["candidates"][0]["samples"][0]["visual_review"]["candidate_sha256"] = digest("wrong")
        with self.assertRaisesRegex(ValueError, "visual review belongs"):
            rank(data)

    def test_visual_failure_can_select_numerically_dominated_candidate(self) -> None:
        data = records()
        choose_fastest(data, 200)
        review_all(data)
        for candidate in data["candidates"]:
            if candidate["id"] in ("fast", "balanced"):
                for sample in candidate["samples"]:
                    sample["visual_review"]["status"] = "fail"
        self.assertEqual(rank(data)["recommended_id"], "dominated")

    def test_baseline_score_and_artifact_variation_require_acknowledgment(self) -> None:
        for kind in ("score", "artifact"):
            data = records()
            choose_fastest(data)
            review_all(data)
            repeat = data["reference"]["samples"][0]["repeats"][0]
            if kind == "score":
                repeat["metrics"]["pixel_mse"]["value"] = 200
            else:
                repeat["sha256"] = digest("new-encoding")
                repeat["metrics"]["pixel_mse"]["candidate_sha256"] = repeat["sha256"]
            result = rank(data)
            with self.subTest(kind=kind):
                self.assertIsNone(result["recommended_id"])
                self.assertEqual(result["selection"]["constraints"]["pixel_mse"]["max"], 125)
                self.assertTrue(result["repeat_observations"]["object@0"]["varied"])
                review_all(data, acknowledge=True)
                self.assertEqual(rank(data)["recommended_id"], "balanced")

    def test_exact_baseline_repeat_does_not_force_exact_candidate(self) -> None:
        data = records()
        choose_fastest(data)
        review_all(data)
        result = rank(data)
        self.assertFalse(result["repeat_observations"]["object@0"]["varied"])
        self.assertEqual(result["recommended_id"], "balanced")
        self.assertGreater(candidate_row(result, "balanced")["metrics"]["pixel_mse"], 0)

    def test_user_can_select_slower_recipe_or_baseline_after_review(self) -> None:
        data = records()
        review_all(data, baseline=True)
        for sample in data["candidates"][0]["samples"]:
            sample["seconds"] = [400]
        data["selection"] = {
            "policy": "user_choice",
            "candidate_id": "closest",
            "rationale": "Prefer this reviewed behavior.",
        }
        result = rank(data)
        self.assertEqual(result["recommended_id"], "closest")
        self.assertEqual(candidate_row(result, "closest")["speedup"], 0.75)
        data["selection"]["candidate_id"] = "baseline"
        self.assertEqual(rank(data)["recommended_id"], "baseline")

    def test_baseline_prevents_an_inferior_recipe_appearing_on_frontier(self) -> None:
        data = records()
        for candidate in data["candidates"]:
            for sample in candidate["samples"]:
                sample["seconds"] = [400]
        self.assertEqual(rank(data)["frontier_ids"], ["baseline"])
        choose_fastest(data)
        review_all(data, baseline=True)
        self.assertEqual(rank(data)["recommended_id"], "baseline")

    def test_higher_is_better_signed_metric_and_latency_budget(self) -> None:
        data = records()
        add_metric(data)
        review_all(data)
        data["selection"] = {
            "policy": "best_metric",
            "metric": "task_score",
            "max_seconds": 180,
            "rationale": "Prefer task performance within latency budget.",
        }
        self.assertEqual(rank(data)["recommended_id"], "balanced")
        data["selection"]["max_seconds"] = 120
        self.assertEqual(rank(data)["recommended_id"], "fast")
        data["metric_definitions"]["task_score"]["direction"] = "min"
        data["selection"]["max_seconds"] = 200
        self.assertEqual(rank(data)["recommended_id"], "closest")

    def test_mixed_metric_frontier_and_multiple_constraints(self) -> None:
        data = records()
        add_metric(data)
        for sample in data["candidates"][3]["samples"]:
            sample["metrics"]["task_score"]["value"] = 0.9
        self.assertIn("dominated", rank(data)["frontier_ids"])
        choose_fastest(data, 150)
        data["selection"]["constraints"]["task_score"] = {"min": 0.8}
        review_all(data)
        self.assertEqual(rank(data)["recommended_id"], "dominated")

    def test_each_case_limit_prevents_averages_hiding_failures(self) -> None:
        data = records()
        choose_fastest(data)
        review_all(data)
        samples = data["candidates"][1]["samples"]
        samples[0]["metrics"]["pixel_mse"]["value"] = 0
        samples[1]["metrics"]["pixel_mse"]["value"] = 240
        self.assertEqual(rank(data)["recommended_id"], "balanced")
        data["selection"]["constraints"]["pixel_mse"]["scope"] = "each_case"
        self.assertEqual(rank(data)["recommended_id"], "closest")

    def test_declared_aggregation_and_per_case_median_times(self) -> None:
        data = records(3)
        add_metric(data)
        for sample, value in zip(data["candidates"][0]["samples"], [0, 100, 500]):
            sample["metrics"]["pixel_mse"]["value"] = value
        data["candidates"][0]["samples"][0]["seconds"] = [190, 200, 999]
        self.assertEqual(candidate_row(rank(data), "closest")["metrics"]["pixel_mse"], 200)
        self.assertEqual(candidate_row(rank(data), "closest")["seconds"], 200)
        for method, expected in [("median", 100), ("worst", 500)]:
            data["metric_definitions"]["pixel_mse"]["aggregation"] = method
            self.assertEqual(candidate_row(rank(data), "closest")["metrics"]["pixel_mse"], expected)
        data["metric_definitions"]["task_score"]["aggregation"] = "worst"
        data["candidates"][0]["samples"][0]["metrics"]["task_score"]["value"] = -0.8
        self.assertEqual(candidate_row(rank(data), "closest")["metrics"]["task_score"], -0.8)

    def test_input_ground_truth_baseline_and_reference_free_targets(self) -> None:
        for target in ("input", "ground_truth", "baseline", "none"):
            data = records()
            add_metric(data, target=target)
            with self.subTest(target=target):
                self.assertEqual(rank(data)["complete_candidates"], 4)
                data["candidates"][0]["samples"][0]["metrics"]["task_score"]["target_sha256"] = digest("wrong")
                with self.assertRaisesRegex(ValueError, "wrong metric target"):
                    rank(data)

    def test_parameters_need_not_reduce_steps_or_include_steps(self) -> None:
        data = records()
        for steps in (35, 40):
            data["candidates"][0]["parameters"]["steps"] = steps
            self.assertEqual(rank(data)["complete_candidates"], 4)
        data["search_space"] = {"guidance": [2, 6], "sampler": ["a", "b"], "cache": [True, False]}
        data["reference"]["parameters"] = {"guidance": 7, "sampler": "a", "cache": False}
        for candidate in data["candidates"]:
            candidate["parameters"] = {"guidance": 2, "sampler": "b", "cache": True}
        self.assertEqual(rank(data)["complete_candidates"], 4)
        data["candidates"][0]["parameters"]["cache"] = 1
        with self.assertRaisesRegex(ValueError, "outside the declared"):
            rank(data)

    def test_incomplete_and_empty_candidates_cannot_be_selected(self) -> None:
        data = records()
        data["candidates"][0]["samples"].pop()
        data["candidates"][1]["samples"] = []
        data["selection"] = {
            "policy": "user_choice",
            "candidate_id": "closest",
            "rationale": "Test incomplete selection.",
        }
        result = rank(data)
        self.assertEqual(result["complete_candidates"], 2)
        self.assertEqual(result["planned_candidates"], 4)
        self.assertEqual(result["excluded"][0]["missing_samples"], ["object@1"])
        self.assertIsNone(result["shortlisted_id"])
        self.assertIsNone(result["recommended_id"])
        data.pop("selection")
        data["candidates"] = []
        self.assertEqual(rank(data)["frontier_ids"], ["baseline"])

    def test_manual_choice_does_not_bypass_limits_or_substitute_after_failed_review(self) -> None:
        data = records()
        review_all(data)
        choose_fastest(data)
        data["selection"].update(policy="user_choice", candidate_id="fast")
        self.assertIsNone(rank(data)["recommended_id"])
        data["selection"]["candidate_id"] = "balanced"
        data["candidates"][1]["samples"][0]["visual_review"]["status"] = "fail"
        self.assertEqual(rank(data)["shortlisted_id"], "balanced")
        self.assertIsNone(rank(data)["recommended_id"])

    def test_flat_metric_is_reported_without_silently_changing_it(self) -> None:
        data = records()
        add_metric(data)
        for candidate in data["candidates"]:
            for sample in candidate["samples"]:
                sample["metrics"]["task_score"]["value"] = 0.2
        result = rank(data)
        self.assertTrue(any("task_score" in warning and "flat" in warning for warning in result["warnings"]))
        self.assertIn("task_score", result["metric_definitions"])

    def test_metric_contract_and_selection_errors_are_explicit(self) -> None:
        for field in ("direction", "target", "aggregation", "implementation", "version", "preprocessing", "units"):
            data = records()
            del data["metric_definitions"]["pixel_mse"][field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"pixel_mse.{field}"):
                rank(data)
        for selection in (
            {"policy": "fastest_feasible", "rationale": "No quality criterion"},
            {"policy": "best_metric", "metric": "missing", "rationale": "unknown"},
            {"policy": "user_choice", "candidate_id": "missing", "rationale": "unknown"},
            {"policy": "explore", "max_seconds": -1},
            {"policy": "explore", "contraints": {}},
            {"policy": "explore", "constraints": {"pixel_mse": {"min": 3, "max": 2}}},
            {"policy": "explore", "constraints": {"pixel_mse": {"max": 1, "scope": "typo"}}},
        ):
            data = records()
            data["selection"] = selection
            with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "records.selection"):
                rank(data)

    def test_invalid_metric_values_do_not_fall_back_or_zero_fill(self) -> None:
        for value in (None, float("nan"), float("inf"), -1, 65026, True, "100", 10**1000):
            data = records()
            data["candidates"][0]["samples"][0]["metrics"]["pixel_mse"]["value"] = value
            with self.subTest(value=repr(value)[:40]), self.assertRaisesRegex(ValueError, "pixel_mse.value"):
                rank(data)
        data = records()
        data["candidates"][0]["samples"][0]["metrics"] = {}
        with self.assertRaisesRegex(ValueError, "missing scores cannot be zero-filled"):
            rank(data)
        data = records()
        data["candidates"][0]["samples"][0]["metrics"] = []
        with self.assertRaisesRegex(ValueError, "metrics: expected an object"):
            rank(data)

    def test_missing_fields_have_contextual_validation_errors(self) -> None:
        for key in ("metrics", "seconds", "sample_id", "sha256", "fingerprint"):
            data = records()
            del data["candidates"][0]["samples"][0][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, rf"candidates\[0\].samples\[0\].{key}"):
                rank(data)
        with self.assertRaisesRegex(ValueError, "records: expected an object"):
            rank([])
        data = records()
        data["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "expected 3"):
            rank(data)

    def test_coverage_provenance_repeat_and_parameter_validation(self) -> None:
        for mutation in (
            "duplicate",
            "unknown",
            "fingerprint",
            "hash",
            "repeat",
            "reference",
            "parameters",
            "id",
            "targets",
        ):
            data = records()
            samples = data["candidates"][0]["samples"]
            if mutation == "duplicate":
                samples.append(copy.deepcopy(samples[0]))
            elif mutation == "unknown":
                samples[0]["sample_id"] = "not-requested"
            elif mutation == "fingerprint":
                samples[0]["fingerprint"] = digest("changed")
            elif mutation == "hash":
                samples[0]["metrics"]["pixel_mse"]["candidate_sha256"] = digest("changed")
            elif mutation == "repeat":
                data["reference"]["samples"][0]["repeats"] = []
            elif mutation == "reference":
                data["reference"]["samples"].pop()
            elif mutation == "parameters":
                data["candidates"][0]["parameters"]["steps"] = 999
            elif mutation == "id":
                data["candidates"][0]["id"] = "baseline"
            else:
                data["reference"]["samples"][0]["targets"]["pixel_mse"] = digest("wrong-baseline")
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                rank(data)

    def test_documented_record_example_is_executable_after_replacing_hashes(self) -> None:
        doc = (SKILL / "references/runtime-and-records.md").read_text()
        data = next(
            json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", doc, re.S) if '"schema_version"' in block
        )
        serialized = json.dumps(data)
        for placeholder in ("EXPERIMENT_SHA256", "BASELINE_SHA256", "REPEAT_SHA256", "CANDIDATE_SHA256"):
            serialized = serialized.replace(placeholder, digest(placeholder))
        result = rank(json.loads(serialized))
        self.assertEqual(result["complete_candidates"], 1)
        self.assertIsNone(result["recommended_id"])

    def test_cli_json_csv_errors_and_overwrite_protection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source, output, csv_path = [base / name for name in ("records.json", "ranking.json", "ranking.csv")]
            data = records()
            add_metric(data)
            source.write_text(json.dumps(data))
            command = [sys.executable, str(SCRIPTS / "rank_recipes.py"), str(source)]
            subprocess.run(command + ["--output", str(output), "--csv", str(csv_path)], check=True, capture_output=True)
            self.assertIsNone(json.loads(output.read_text())["recommended_id"])
            with csv_path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 5)
            self.assertIn("metric:task_score", rows[0])
            before = source.read_bytes()
            for args in (["--output", str(source)], ["--output", str(output), "--csv", str(output)]):
                process = subprocess.run(command + args, capture_output=True, text=True)
                self.assertNotEqual(process.returncode, 0)
                self.assertNotIn("Traceback", process.stderr)
            self.assertEqual(source.read_bytes(), before)
            del data["candidates"][0]["samples"][0]["metrics"]
            source.write_text(json.dumps(data))
            process = subprocess.run(command + ["--output", str(output)], capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("records.candidates[0].samples[0].metrics: required field is missing", process.stderr)
            self.assertNotIn("Traceback", process.stderr)


class VideoTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)

    def video(self, name: str, levels: list[int], fps: int = 24, size: int = 16, pts: list[int] | None = None) -> Path:
        path = self.base / name
        with av.open(str(path), "w") as output:
            stream = output.add_stream("ffv1", rate=fps)
            stream.width = stream.height = size
            stream.pix_fmt = "bgr0"
            for index, level in enumerate(levels):
                frame = av.VideoFrame.from_ndarray(np.full((size, size, 3), level, dtype=np.uint8), format="rgb24")
                frame.pts = pts[index] if pts is not None else index
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        return path

    def test_known_error_exact_match_and_conditioning_frame(self) -> None:
        reference = self.video("reference.mkv", [50, 50, 50])
        candidate = self.video("candidate.mkv", [50, 60, 60])
        result, rows = compare(reference, candidate, {"width": 16, "height": 16, "frames": 3, "fps": 24})
        self.assertAlmostEqual(result["mse"], 200 / 3)
        self.assertEqual(result["mse_excluding_first"], 100)
        self.assertAlmostEqual(result["psnr_db"], 10 * math.log10(255**2 / (200 / 3)))
        self.assertEqual(len(rows), 3)
        same, _ = compare(reference, reference)
        self.assertTrue(same["exact_match"])
        self.assertIsNone(same["psnr_db"])
        self.assertEqual(result["reference_sha256"], hashlib.sha256(reference.read_bytes()).hexdigest())

    def test_mismatched_shape_count_fps_and_timeline_are_rejected(self) -> None:
        reference = self.video("reference.mkv", [50] * 3)
        for name, options in [
            ("count", {"levels": [50] * 2}),
            ("size", {"levels": [50] * 3, "size": 20}),
            ("fps", {"levels": [50] * 3, "fps": 12}),
            ("timeline", {"levels": [50] * 3, "pts": [0, 1, 3]}),
        ]:
            candidate = self.video(f"{name}.mkv", **options)
            with self.subTest(name=name), self.assertRaises(ValueError):
                compare(reference, candidate)

    def test_expected_format_validation_and_single_frame(self) -> None:
        reference = self.video("reference.mkv", [50] * 3)
        expected = {"width": 16, "height": 16, "frames": 3, "fps": 24}
        for key, value in [
            ("width", 20),
            ("frames", 4),
            ("fps", 12),
            ("fps", float("nan")),
            ("frames", True),
            ("width", -1),
            ("fps", "24"),
        ]:
            bad = {**expected, key: value}
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                compare(reference, reference, bad)
        single = self.video("single.mkv", [50])
        result, _ = compare(single, single)
        self.assertIsNone(result["mse_excluding_first"])

    def test_video_cli_outputs_and_input_overwrite_protection(self) -> None:
        reference = self.video("reference.mkv", [50] * 3)
        candidate = self.video("candidate.mkv", [50, 60, 60])
        output = self.base / "metrics.json"
        csv_path = self.base / "frames.csv"
        command = [sys.executable, str(SCRIPTS / "video_metrics.py"), str(reference), str(candidate)]
        subprocess.run(
            command + ["--output", str(output), "--frames-csv", str(csv_path)], check=True, capture_output=True
        )
        self.assertEqual(json.loads(output.read_text())["frames_compared"], 3)
        self.assertEqual(len(csv_path.read_text().splitlines()), 4)
        before = reference.read_bytes()
        process = subprocess.run(command + ["--output", str(reference)], capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)
        self.assertEqual(reference.read_bytes(), before)
        self.assertNotIn("Traceback", process.stderr)


if __name__ == "__main__":
    unittest.main()
